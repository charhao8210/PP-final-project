/*
 * MPI 版 M1–M4
 *
 * 分配（-s）：
 *   block    M1：rank r 負責連續的 [1 + (N-1)·r/P, 1 + (N-1)·(r+1)/P)
 *   cyclic   M2：切成 -c 個數字一塊，第 g 塊給 rank g mod P
 *   dynamic  M3：master-worker。rank 0 發區塊給閒置的 worker；worker 要新工作時順便帶回上一塊的結果。
 *                加 --master-works 時，master 在兩次服務之間自己也算區塊
 * 記憶化（--variant）：
 *   none     (a) 不記憶化
 *   local    (b) 每個 rank 自己建立完整的 [1, M) 表（重複計算、零通訊）
 *   bcast    (c) rank 0 建表後 MPI_Bcast 給所有 rank
 *   shared   每個 rank 一張邊算邊填的表
 * Hybrid（M4）：-T > 1（只配合 block）。每個 rank 用 T 個執行緒、rank 內 dynamic 分配，共用 rank 的表：
 *   shared = rank 內的 T3；local／bcast = 表先建好再唯讀 = rank 內的 T4。
 *
 * 歸約：(best_n, best_steps) 用 MPI_Type_create_struct 自訂型別 + MPI_Op_create 自訂運算；
 *       sum_steps、lookups、hits 用 MPI_Reduce(MPI_SUM)；各 rank 的時間與工作量用 MPI_Gather。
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

/* ---------- 自訂 argmax 型別與歸約運算 ---------- */
typedef struct { uint64_t n; uint32_t steps; } cz_best;

static void best_op(void *in, void *inout, int *len, MPI_Datatype *dt)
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
    MPI_Datatype ty[2] = {MPI_UINT64_T, MPI_UINT32_T}, tmp, t;
    MPI_CHECK(MPI_Type_create_struct(2, bl, disp, ty, &tmp));
    MPI_CHECK(MPI_Type_create_resized(tmp, 0, sizeof(cz_best), &t));   /* 包含結構尾端的 padding */
    MPI_CHECK(MPI_Type_commit(&t));
    MPI_CHECK(MPI_Type_free(&tmp));
    return t;
}

/* 用 T 個執行緒處理一段範圍；回傳最慢執行緒的計算時間 */
static double run_threads(const cz_opts *o, uint16_t *memo, uint64_t M, uint64_t lo, uint64_t hi, int count, cz_acc *out)
{
    cz_team tm;
    memset(&tm, 0, sizeof tm);
    tm.T = o->threads;
    tm.sched = o->threads > 1 ? CZ_DYNAMIC : CZ_BLOCK;
    tm.chunk = 4096;
    tm.o = o;
    tm.M = M;
    tm.shared_memo = memo;
    tm.phase[0] = (cz_phase){lo, hi, count};
    tm.nphase = 1;
    cz_team_run(&tm);
    double tmax = 0;
    for (int t = 0; t < tm.T; t++) {
        cz_acc_merge(out, &tm.res[t].acc);
        if (tm.res[t].t_compute > tmax) tmax = tm.res[t].t_compute;
    }
    free(tm.res);
    return tmax;
}

/* ---------- M3：master-worker ---------- */
enum { TAG_REQ = 1, TAG_WORK = 2 };
#define STOP UINT64_MAX

/* 請求訊息 = 上一塊的部分結果：best_n, best_steps, sum, count, lookups, hits */
static void pack(const cz_acc *a, uint64_t m[6])
{
    m[0] = a->best_n; m[1] = a->best_steps; m[2] = a->sum; m[3] = a->count; m[4] = a->st.lookups; m[5] = a->st.hits;
}
static void unpack(const uint64_t m[6], cz_acc *a)
{
    a->best_n = m[0]; a->best_steps = (uint32_t)m[1]; a->sum = m[2]; a->count = m[3]; a->st.lookups = m[4]; a->st.hits = m[5];
}

static void do_chunk(const cz_opts *o, const cz_ctx *c, uint64_t g, cz_acc *acc)
{
    uint64_t a = 1 + g * o->chunk, b = a + o->chunk < o->N ? a + o->chunk : o->N;
    cz_range(c, a, b, acc, 1);
}

static void master(const cz_opts *o, const cz_ctx *c, int P, cz_acc *acc, double *t_comp, double *t_comm)
{
    uint64_t G = (o->N - 1 + o->chunk - 1) / o->chunk, next = 0, msg[6];
    int active = P - 1, works = o->master_works || P == 1;
    MPI_Status st;
    while (active > 0 || (works && next < G)) {
        double t0 = MPI_Wtime();
        int flag = 1;   /* master 不計算時，直接阻塞等請求 */
        if (works && next < G) MPI_CHECK(MPI_Iprobe(MPI_ANY_SOURCE, TAG_REQ, MPI_COMM_WORLD, &flag, &st));
        if (flag && active > 0) {   /* 收下結果，回覆下一塊或 STOP */
            MPI_CHECK(MPI_Recv(msg, 6, MPI_UINT64_T, MPI_ANY_SOURCE, TAG_REQ, MPI_COMM_WORLD, &st));
            cz_acc part;
            unpack(msg, &part);
            cz_acc_merge(acc, &part);
            uint64_t g = next < G ? next++ : STOP;
            if (g == STOP) active--;
            MPI_CHECK(MPI_Send(&g, 1, MPI_UINT64_T, st.MPI_SOURCE, TAG_WORK, MPI_COMM_WORLD));
            *t_comm += MPI_Wtime() - t0;
        } else {                    /* 沒有人在等：master 自己算一塊 */
            *t_comm += MPI_Wtime() - t0;
            double t1 = MPI_Wtime();
            do_chunk(o, c, next++, acc);
            *t_comp += MPI_Wtime() - t1;
        }
    }
}

static void worker(const cz_opts *o, const cz_ctx *c, double *t_comp, double *t_comm, cz_acc *mine)
{
    cz_acc part;
    cz_acc_init(&part);
    uint64_t msg[6], g;
    for (;;) {
        double t0 = MPI_Wtime();
        pack(&part, msg);
        MPI_CHECK(MPI_Send(msg, 6, MPI_UINT64_T, 0, TAG_REQ, MPI_COMM_WORLD));
        MPI_CHECK(MPI_Recv(&g, 1, MPI_UINT64_T, 0, TAG_WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        *t_comm += MPI_Wtime() - t0;
        cz_acc_merge(mine, &part);   /* 只為了明細；答案已經交給 master */
        cz_acc_init(&part);
        if (g == STOP) break;
        double t1 = MPI_Wtime();
        do_chunk(o, c, g, &part);
        *t_comp += MPI_Wtime() - t1;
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
    static const char *names[] = {"none", "local", "bcast", "shared"};
    int kind = -1;
    for (int i = 0; i < 4; i++) if (!strcmp(o.variant, names[i])) kind = i;
    const char *err = NULL;
    if (kind < 0) err = "--variant must be none|local|bcast|shared";
    else if (o.threads > 1 && o.sched != CZ_BLOCK) err = "hybrid (-T > 1) supports only -s block";
    else if (o.threads > 1 && provided < MPI_THREAD_FUNNELED) err = "MPI_THREAD_FUNNELED not provided";
    if (err) {
        if (!rank) fprintf(stderr, "mpi: %s\n", err);
        MPI_Finalize();
        return 1;
    }
    MPI_Datatype best_t = make_best_type();
    MPI_Op best;
    MPI_CHECK(MPI_Op_create(best_op, 1 /* 可交換 */, &best));

    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double t0 = MPI_Wtime(), t_comm = 0, t_comp = 0;

    /* ---------- setup：配置與建表 ---------- */
    uint64_t M = kind ? cz_memo_size(&o, 100000000LL) : 0;
    uint16_t *memo = cz_memo_alloc(M);
    cz_acc acc, junk;
    cz_acc_init(&acc);
    cz_acc_init(&junk);
    if (M > 1 && (kind == 1 || (kind == 2 && rank == 0)))
        run_threads(&o, memo, M, 1, M, 0, &junk);   /* 建表，不計入答案 */
    double t_bc = MPI_Wtime();
    if (M > 1 && kind == 2) {   /* 分段廣播：MPI 的 count 是 int，表大於 2 GB 時要切 */
        size_t bytes = M * sizeof(uint16_t), piece = (size_t)1 << 30;
        for (size_t off = 0; off < bytes; off += piece)
            MPI_CHECK(MPI_Bcast((char *)memo + off, (int)(bytes - off < piece ? bytes - off : piece), MPI_BYTE, 0, MPI_COMM_WORLD));
    }
    t_comm += MPI_Wtime() - t_bc;

    /* ---------- 計算 ---------- */
    cz_ctx c;
    cz_ctx_init(&c, &o, memo, M, 0);
    cz_acc mine;   /* 本 rank 實際處理的工作量（明細用） */
    cz_acc_init(&mine);
    if (o.sched == CZ_BLOCK) {
        uint64_t n = o.N - 1;
        t_comp = run_threads(&o, memo, M, 1 + n * rank / P, 1 + n * (rank + 1) / P, 1, &acc);
        mine = acc;
    } else if (o.sched == CZ_CYCLIC) {
        double t1 = MPI_Wtime();
        for (uint64_t g = (uint64_t)rank; 1 + g * o.chunk < o.N; g += (uint64_t)P) do_chunk(&o, &c, g, &acc);
        t_comp = MPI_Wtime() - t1;
        mine = acc;
    } else {
        if (rank == 0) { master(&o, &c, P, &acc, &t_comp, &t_comm); mine = acc; }
        else worker(&o, &c, &t_comp, &t_comm, &mine);
    }
    double t_red = MPI_Wtime();

    /* ---------- 歸約（worker 的答案已交給 master，自己的累加器是空的，不會重複計算）---------- */
    cz_best b = {acc.best_n, acc.best_steps}, gb;
    uint64_t sums[3] = {acc.sum, acc.st.lookups, acc.st.hits}, gs[3];
    MPI_CHECK(MPI_Reduce(&b, &gb, 1, best_t, best, 0, MPI_COMM_WORLD));
    MPI_CHECK(MPI_Reduce(sums, gs, 3, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD));
    double t_end = MPI_Wtime();
    t_comm += t_end - t_red;

    double my[6] = {t_comp, t_comm, (double)mine.count, (double)mine.sum, (double)mine.st.lookups, (double)mine.st.hits};
    double all[6 * 256];
    if (P > 256) { if (!rank) fprintf(stderr, "at most 256 ranks\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    MPI_CHECK(MPI_Gather(my, 6, MPI_DOUBLE, all, 6, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        cz_acc g;
        cz_acc_init(&g);
        g.best_n = gb.n; g.best_steps = gb.steps; g.sum = gs[0]; g.st.lookups = gs[1]; g.st.hits = gs[2];
        int skip0 = (o.sched == CZ_DYNAMIC && !o.master_works && P > 1);   /* master 不計算時不算進 imbalance */
        double tc[256], cmax = 0, commmax = 0;
        int nw = 0;
        for (int r = 0; r < P; r++) {
            if (all[6 * r + 1] > commmax) commmax = all[6 * r + 1];
            if (r == 0 && skip0) continue;
            tc[nw++] = all[6 * r];
            if (all[6 * r] > cmax) cmax = all[6 * r];
        }
        char base[64];
        snprintf(base, sizeof base, "%s%s", names[kind], (o.sched == CZ_DYNAMIC && o.master_works) ? "+masterworks" : "");
        cz_report rep;
        cz_report_init(&rep, o.threads > 1 ? "mpi_hybrid" : "mpi", &o, M);
        rep.variant = cz_label(&o, base);
        rep.threads = o.threads;
        rep.ranks = P;
        rep.sched = o.sched == CZ_DYNAMIC ? "master" : cz_sched_name[o.sched];
        rep.chunk = o.sched == CZ_BLOCK ? -1 : (long long)o.chunk;
        rep.setup_s = t_bc - t0;   /* rank 0 的配置 + 建表；廣播算在 comm_s */
        rep.compute_s = cmax;
        rep.comm_s = commmax;
        rep.total_s = t_end - t0;
        rep.imbalance = cz_imbalance(tc, nw);
        if (M) { rep.lookups = (long long)g.st.lookups; rep.hits = (long long)g.st.hits; }
        if (!o.quiet)
            printf("N=%llu P=%d T=%d best_n=%llu best_steps=%u sum_steps=%llu (total %.3f s, imbalance %.3f)\n",
                   (unsigned long long)o.N, P, o.threads, (unsigned long long)g.best_n, g.best_steps,
                   (unsigned long long)g.sum, rep.total_s, rep.imbalance);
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
    }
    MPI_Op_free(&best);
    MPI_Type_free(&best_t);
    free(memo);
    MPI_Finalize();
    return 0;
}
