/*
 * MPI 版 M1–M4
 *
 * 分配（-s）：
 *   block    M1：rank r 負責 [1 + (N-1)·r/P, 1 + (N-1)·(r+1)/P)
 *   cyclic   M2：以 chunk 為單位輪流分給各 rank（第 g 塊給 rank g mod P）
 *   dynamic  M3：master-worker。rank 0 發 chunk 給閒置的 worker；worker 要新工作時順便帶回上一塊的結果。
 *                --master-works：master 在兩次服務之間自己也算 chunk
 * 記憶化（--variant）：
 *   none     (a) 不記憶化
 *   local    (b) 每個 rank 自己建立完整的 [1, M) 表（重複計算、零通訊）
 *   bcast    (c) rank 0 建表後 MPI_Bcast 給所有 rank
 *   shared   各 rank 一張邊算邊填的表（rank 內執行緒共用，同 T3）
 * Hybrid（M4）：-T > 1 時每個 rank 內用 Pthreads（cz_threads.h）。shared = rank 內 T3；
 *   local／bcast 的表由 rank 內的執行緒平行建立，之後唯讀 = rank 內 T4。M3 僅支援 -T 1。
 *
 * 歸約：
 *   (best_n, best_steps)：MPI_Type_create_struct 自訂型別 + MPI_Op_create 自訂「步數大者優先、同步數取小 n」
 *   sum_steps、lookups、hits：MPI_Reduce(MPI_UINT64_T, MPI_SUM)
 *   各 rank 的計算時間、通訊時間、工作量：MPI_Gather → imbalance 與明細
 */
#include <mpi.h>
#include "../common/cz_threads.h"

static void mpi_check(int rc, const char *what, int line)
{
    if (rc != MPI_SUCCESS) {
        char msg[MPI_MAX_ERROR_STRING];
        int len;
        MPI_Error_string(rc, msg, &len);
        fprintf(stderr, "MPI error in %s (line %d): %s\n", what, line, msg);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define MPI_CHECK(call) mpi_check((call), #call, __LINE__)

/* ---- 自訂 argmax 型別與歸約運算 ---- */
typedef struct { uint64_t n; uint32_t steps; } cz_best;

static void cz_best_op(void *in, void *inout, int *len, MPI_Datatype *dt)
{
    (void)dt;
    cz_best *a = (cz_best *)in, *b = (cz_best *)inout;
    for (int i = 0; i < *len; i++)
        if (cz_better(a[i].n, a[i].steps, b[i].n, b[i].steps)) b[i] = a[i];
}

static MPI_Datatype make_best_type(void)
{
    int bl[2] = {1, 1};
    MPI_Aint disp[2] = {offsetof(cz_best, n), offsetof(cz_best, steps)};
    MPI_Datatype types[2] = {MPI_UINT64_T, MPI_UINT32_T}, tmp, t;
    MPI_CHECK(MPI_Type_create_struct(2, bl, disp, types, &tmp));
    MPI_CHECK(MPI_Type_create_resized(tmp, 0, sizeof(cz_best), &t));   /* 包含結構尾端的 padding */
    MPI_CHECK(MPI_Type_commit(&t));
    MPI_CHECK(MPI_Type_free(&tmp));
    return t;
}

/* 大表分段廣播：MPI 的 count 是 int，M = 1e9 時 2 GB 會超過 */
static void bcast_big(void *buf, size_t bytes)
{
    const size_t piece = (size_t)1 << 30;
    for (size_t off = 0; off < bytes; off += piece) {
        size_t n = bytes - off < piece ? bytes - off : piece;
        MPI_CHECK(MPI_Bcast((char *)buf + off, (int)n, MPI_BYTE, 0, MPI_COMM_WORLD));
    }
}

/* 用本 rank 的 T 個執行緒處理一個工作域（threads 之間用 dynamic 分配） */
static void run_team(const cz_opts *o, uint16_t *memo, uint64_t M, cz_domain dom, cz_acc *out, double *tmax)
{
    cz_team tm;
    memset(&tm, 0, sizeof tm);
    tm.T = o->threads;
    tm.sched = (o->threads > 1) ? CZ_DYNAMIC : CZ_BLOCK;
    tm.o = o;
    tm.M = M;
    tm.shared_memo = memo;
    tm.res = cz_tres_alloc(o->threads);
    if (tm.sched == CZ_BLOCK && dom.stride == 1) dom.chunk = 1;
    tm.dom[0] = dom;
    tm.ndom = 1;
    cz_team_run(&tm);
    for (int t = 0; t < o->threads; t++) {
        cz_acc_merge(out, &tm.res[t].acc);
        if (tm.res[t].t_compute > *tmax) *tmax = tm.res[t].t_compute;
    }
    free(tm.res);
}

/* ---- M3：master-worker ---- */
enum { TAG_REQ = 1, TAG_WORK = 2 };
#define STOP UINT64_MAX

/* 工作請求訊息 = 上一塊的部分結果（6 個 uint64）：best_n, best_steps, sum, count, lookups, hits */
static void pack(const cz_acc *a, uint64_t m[6])
{
    m[0] = a->best_n; m[1] = a->best_steps; m[2] = a->sum; m[3] = a->count; m[4] = a->st.lookups; m[5] = a->st.hits;
}
static void unpack(const uint64_t m[6], cz_acc *a)
{
    a->best_n = m[0]; a->best_steps = (uint32_t)m[1]; a->sum = m[2]; a->count = m[3]; a->st.lookups = m[4]; a->st.hits = m[5];
}

static void chunk_range(const cz_opts *o, uint64_t g, uint64_t *a0, uint64_t *a1)
{
    *a0 = 1 + g * o->chunk;
    *a1 = *a0 + o->chunk < o->N ? *a0 + o->chunk : o->N;
}

static void master(const cz_opts *o, const cz_ctx *c, int P, cz_acc *acc, double *t_comp, double *t_comm,
                   uint64_t *served)
{
    uint64_t G = (o->N - 1 + o->chunk - 1) / o->chunk, next = 0;
    int active = P - 1;
    int works = o->master_works || P == 1;
    uint64_t msg[6];
    MPI_Status stv;
    while (active > 0 || (works && next < G)) {
        int flag = 1;
        double tc = MPI_Wtime();
        if (works && next < G) MPI_CHECK(MPI_Iprobe(MPI_ANY_SOURCE, TAG_REQ, MPI_COMM_WORLD, &flag, &stv));
        if (flag && active > 0) {   /* 服務一個請求：收下結果，回覆下一塊或 STOP */
            MPI_CHECK(MPI_Recv(msg, 6, MPI_UINT64_T, MPI_ANY_SOURCE, TAG_REQ, MPI_COMM_WORLD, &stv));
            cz_acc part;
            unpack(msg, &part);
            cz_acc_merge(acc, &part);
            uint64_t g = next < G ? next++ : STOP;
            if (g == STOP) active--;
            else (*served)++;
            MPI_CHECK(MPI_Send(&g, 1, MPI_UINT64_T, stv.MPI_SOURCE, TAG_WORK, MPI_COMM_WORLD));
            *t_comm += MPI_Wtime() - tc;
            continue;
        }
        *t_comm += MPI_Wtime() - tc;
        if (works && next < G) {    /* 沒有待服務的請求：master 自己算一塊 */
            double t0 = MPI_Wtime();
            uint64_t a0, a1;
            chunk_range(o, next++, &a0, &a1);
            cz_range(c, a0, a1, acc, 1);
            *t_comp += MPI_Wtime() - t0;
        }
    }
}

static void worker(const cz_opts *o, const cz_ctx *c, double *t_comp, double *t_comm, cz_acc *total)
{
    cz_acc part;
    cz_acc_init(&part);
    uint64_t msg[6], g;
    for (;;) {
        double tc = MPI_Wtime();
        pack(&part, msg);
        MPI_CHECK(MPI_Send(msg, 6, MPI_UINT64_T, 0, TAG_REQ, MPI_COMM_WORLD));
        MPI_CHECK(MPI_Recv(&g, 1, MPI_UINT64_T, 0, TAG_WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        *t_comm += MPI_Wtime() - tc;
        cz_acc_merge(total, &part);   /* 只為了明細統計；答案已經交給 master */
        cz_acc_init(&part);
        if (g == STOP) break;
        double t0 = MPI_Wtime();
        uint64_t a0, a1;
        chunk_range(o, g, &a0, &a1);
        cz_range(c, a0, a1, &part, 1);
        *t_comp += MPI_Wtime() - t0;
    }
}

int main(int argc, char **argv)
{
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &P));

    cz_opts o;
    cz_parse(argc, argv, &o, "none");
    if (!o.opt_given) o.merge = o.ctz = 1;
    int memo_kind;   /* 0 none, 1 local, 2 bcast, 3 shared */
    if (!strcmp(o.variant, "none")) memo_kind = 0;
    else if (!strcmp(o.variant, "local")) memo_kind = 1;
    else if (!strcmp(o.variant, "bcast")) memo_kind = 2;
    else if (!strcmp(o.variant, "shared")) memo_kind = 3;
    else { if (!rank) fprintf(stderr, "mpi: --variant must be none|local|bcast|shared\n"); MPI_Finalize(); return 1; }
    if (o.threads > 1 && provided < MPI_THREAD_FUNNELED) {
        if (!rank) fprintf(stderr, "MPI library does not provide MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (o.sched == CZ_DYNAMIC && o.threads > 1) {
        if (!rank) fprintf(stderr, "master-worker (-s dynamic) supports only -T 1\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Datatype best_t = make_best_type();
    MPI_Op best_op;
    MPI_CHECK(MPI_Op_create(cz_best_op, 1 /* commutative */, &best_op));

    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double t0 = MPI_Wtime(), t_comm = 0, t_comp = 0;

    /* ---- setup：配置與建表 ---- */
    uint64_t M = memo_kind ? cz_memo_size(&o, 100000000LL) : 0;
    uint16_t *memo = cz_memo_alloc(M);
    cz_acc acc;
    cz_acc_init(&acc);
    if (M > 1 && (memo_kind == 1 || (memo_kind == 2 && rank == 0))) {
        /* 用本 rank 的執行緒平行建表（-T 1 時就是循序建表）；不計入答案 */
        cz_domain d = {1, M, 4096, 0, 1, 0};
        cz_acc junk;
        cz_acc_init(&junk);
        double tm = 0;
        run_team(&o, memo, M, d, &junk, &tm);
    }
    double t_bc = MPI_Wtime();
    if (M > 1 && memo_kind == 2) bcast_big(memo, M * sizeof(uint16_t));
    double t_setup_end = MPI_Wtime();
    t_comm += t_setup_end - t_bc;

    /* ---- 計算 ---- */
    cz_ctx c;
    cz_ctx_init(&c, &o, memo, M, 0);
    double tc0 = MPI_Wtime();
    uint64_t served = 0;
    cz_acc mine;   /* 本 rank 實際處理的工作量（明細用） */
    cz_acc_init(&mine);
    if (o.sched == CZ_DYNAMIC) {
        if (rank == 0) master(&o, &c, P, &acc, &t_comp, &t_comm, &served);
        else worker(&o, &c, &t_comp, &t_comm, &mine);
        if (rank == 0) mine = acc;
    } else {
        cz_domain d;
        if (o.sched == CZ_BLOCK) {
            uint64_t n = o.N - 1;
            d = (cz_domain){1 + n * (uint64_t)rank / P, 1 + n * (uint64_t)(rank + 1) / P, 4096, 0, 1, 1};
            if (o.threads == 1) d.chunk = 1;
        } else {
            d = (cz_domain){1, o.N, o.chunk, (uint64_t)rank, (uint64_t)P, 1};
        }
        double tm = 0;
        run_team(&o, memo, M, d, &acc, &tm);   /* -T 1 時就是單執行緒 */
        t_comp = MPI_Wtime() - tc0;
        mine = acc;
    }
    double tc1 = MPI_Wtime();

    /* ---- 歸約 ---- */
    cz_best b = {acc.best_n, acc.best_steps}, gb;
    uint64_t sums[3] = {acc.sum, acc.st.lookups, acc.st.hits}, gs[3];
    MPI_CHECK(MPI_Reduce(&b, &gb, 1, best_t, best_op, 0, MPI_COMM_WORLD));
    MPI_CHECK(MPI_Reduce(sums, gs, 3, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD));
    double t_end = MPI_Wtime();
    t_comm += t_end - tc1;

    /* 各 rank 的時間與工作量 → rank 0 */
    double mystat[6] = {t_comp, t_comm, (double)mine.count, (double)mine.sum, (double)mine.st.lookups, (double)mine.st.hits};
    double *all = rank == 0 ? (double *)cz_malloc(sizeof(double) * 6 * P) : NULL;
    MPI_CHECK(MPI_Gather(mystat, 6, MPI_DOUBLE, all, 6, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        cz_acc g;
        cz_acc_init(&g);
        g.best_n = gb.n; g.best_steps = gb.steps; g.sum = gs[0]; g.st.lookups = gs[1]; g.st.hits = gs[2];
        /* master 不計算時，imbalance 只看 worker */
        int skip0 = (o.sched == CZ_DYNAMIC && !o.master_works && P > 1);
        double *tcomp = (double *)cz_malloc(sizeof(double) * P);
        double cmax = 0, commmax = 0;
        int nw = 0;
        for (int r = skip0; r < P; r++) {
            tcomp[nw++] = all[6 * r];
            if (all[6 * r] > cmax) cmax = all[6 * r];
        }
        for (int r = 0; r < P; r++) if (all[6 * r + 1] > commmax) commmax = all[6 * r + 1];

        static const char *names[] = {"none", "local", "bcast", "shared"};
        cz_report rep;
        cz_report_init(&rep, o.threads > 1 ? "mpi_hybrid" : "mpi", &o, M);
        char base[64];
        snprintf(base, sizeof base, "%s%s", names[memo_kind], (o.sched == CZ_DYNAMIC && o.master_works) ? "+masterworks" : "");
        rep.variant = cz_label(&o, base);
        rep.threads = o.threads;
        rep.ranks = P;
        rep.sched = o.sched == CZ_DYNAMIC ? "master" : cz_sched_name[o.sched];
        rep.chunk = o.sched == CZ_BLOCK ? -1 : (long long)o.chunk;
        rep.setup_s = t_bc - t0;   /* rank 0 的配置 + 建表；廣播時間算在 comm_s */
        rep.compute_s = cmax;
        rep.comm_s = commmax;
        rep.total_s = t_end - t0;
        rep.imbalance = cz_imbalance(tcomp, nw);
        if (M) { rep.lookups = (long long)g.st.lookups; rep.hits = (long long)g.st.hits; }
        if (!o.quiet)
            printf("N=%llu P=%d T=%d best_n=%llu best_steps=%u sum_steps=%llu (total %.3f s, imbalance %.3f, chunks served %llu)\n",
                   (unsigned long long)o.N, P, o.threads, (unsigned long long)g.best_n, g.best_steps,
                   (unsigned long long)g.sum, rep.total_s, rep.imbalance, (unsigned long long)served);
        FILE *df = cz_detail_open(o.detail);
        for (int r = 0; r < P && df; r++) {
            cz_acc x;
            cz_acc_init(&x);
            x.count = (uint64_t)all[6 * r + 2]; x.sum = (uint64_t)all[6 * r + 3];
            x.st.lookups = (uint64_t)all[6 * r + 4]; x.st.hits = (uint64_t)all[6 * r + 5];
            cz_detail_row(df, &rep, r, &x, all[6 * r]);
        }
        if (df) fclose(df);
        cz_print_csv(&rep, &g);
        free(tcomp);
        free(all);
    }
    MPI_Op_free(&best_op);
    MPI_Type_free(&best_t);
    free(memo);
    MPI_Finalize();
    return 0;
}
