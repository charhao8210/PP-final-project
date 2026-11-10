#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include <omp.h>

#include <cuda.h>
#include <cuda_runtime.h>

/* [PORT] 錯誤檢查：原版完全不檢查 CUDA API 回傳值。CUDA_CHECK 失敗即中止；
   CUDA_WARN 只印警告後繼續 —— 用在 cudaMemcpyToSymbol，保留原版「K*D > 1088 時靜默算錯」的行為（E6 要展示）。 */
#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); exit(1); } } while (0)
#define CUDA_WARN(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "[PORT] warning: %s failed (%s); original code ignores this error\n", #call, cudaGetErrorString(e_)); } } while (0)

/* [PORT] 計時累加器（每輪各段時間的總和，kmeans_clustering.c 讀取後換算成每輪平均） */
extern "C" { double km_h2d_ms = 0, km_kernel_ms = 0, km_d2h_ms = 0, km_cpu_ms = 0, km_tex_ms = 0; int km_device = 0; }
static cudaEvent_t km_ev[5];
static int km_ev_init = 0;
#include "../../../common/kmeans_common.h"

#define THREADS_PER_DIM 16
#define BLOCKS_PER_DIM 16
#define THREADS_PER_BLOCK THREADS_PER_DIM*THREADS_PER_DIM

#include "kmeans_cuda_kernel.cu"


//#define BLOCK_DELTA_REDUCE
//#define BLOCK_CENTER_REDUCE

#define CPU_DELTA_REDUCE
#define CPU_CENTER_REDUCE

extern "C"
int setup(int argc, char** argv);									/* function prototype */

// GLOBAL!!!!!
unsigned int num_threads_perdim = THREADS_PER_DIM;					/* sqrt(256) -- see references for this choice */
unsigned int num_blocks_perdim = BLOCKS_PER_DIM;					/* temporary */
unsigned int num_threads = num_threads_perdim*num_threads_perdim;	/* number of threads */
unsigned int num_blocks = num_blocks_perdim*num_blocks_perdim;		/* number of blocks */

/* _d denotes it resides on the device */
int    *membership_new;												/* newly assignment membership */
float  *feature_d;													/* inverted data array */
float  *feature_flipped_d;											/* original (not inverted) data array */
int    *membership_d;												/* membership on the device */
float  *block_new_centers;											/* sum of points in a cluster (per block) */
float  *clusters_d;													/* cluster centers on the device */
float  *block_clusters_d;											/* per block calculation of cluster centers */
int    *block_deltas_d;												/* per block calculation of deltas */


/* -------------- allocateMemory() ------------------- */
/* allocate device memory, calculate number of blocks and threads, and invert the data array */
extern "C"
void allocateMemory(int npoints, int nfeatures, int nclusters, float **features)
{	
	num_blocks = npoints / num_threads;
	if (npoints % num_threads > 0)		/* defeat truncation */
		num_blocks++;

	num_blocks_perdim = sqrt((double) num_blocks);
	while (num_blocks_perdim * num_blocks_perdim < num_blocks)	// defeat truncation (should run once)
		num_blocks_perdim++;

	num_blocks = num_blocks_perdim*num_blocks_perdim;

	/* allocate memory for memory_new[] and initialize to -1 (host) */
	membership_new = (int*) malloc(npoints * sizeof(int));
	for(int i=0;i<npoints;i++) {
		membership_new[i] = -1;
	}

	/* allocate memory for block_new_centers[] (host) */
	block_new_centers = (float *) malloc(nclusters*nfeatures*sizeof(float));
	
	/* allocate memory for feature_flipped_d[][], feature_d[][] (device) */
	CUDA_CHECK(cudaMalloc((void**) &feature_flipped_d, (size_t)npoints*nfeatures*sizeof(float)));   /* [PORT] CUDA_CHECK */
	CUDA_CHECK(cudaMemcpy(feature_flipped_d, features[0], (size_t)npoints*nfeatures*sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMalloc((void**) &feature_d, (size_t)npoints*nfeatures*sizeof(float)));
		
	/* invert the data array (kernel execution) */	
	invert_mapping<<<num_blocks,num_threads>>>(feature_flipped_d,feature_d,npoints,nfeatures);
	CUDA_CHECK(cudaGetLastError());   /* [PORT] */
		
	/* allocate memory for membership_d[] and clusters_d[][] (device) */
	CUDA_CHECK(cudaMalloc((void**) &membership_d, npoints*sizeof(int)));   /* [PORT] CUDA_CHECK */
	CUDA_CHECK(cudaMalloc((void**) &clusters_d, nclusters*nfeatures*sizeof(float)));
	CUDA_CHECK(cudaDeviceSynchronize());   /* [PORT] 讓 setup 計時包含 invert_mapping 完成 */
	if (!km_ev_init) { for (int e = 0; e < 5; e++) CUDA_CHECK(cudaEventCreate(&km_ev[e])); km_ev_init = 1; }   /* [PORT] */

	
#ifdef BLOCK_DELTA_REDUCE
	// allocate array to hold the per block deltas on the gpu side
	
	cudaMalloc((void**) &block_deltas_d, num_blocks_perdim * num_blocks_perdim * sizeof(int));
	//cudaMemcpy(block_delta_d, &delta_h, sizeof(int), cudaMemcpyHostToDevice);
#endif

#ifdef BLOCK_CENTER_REDUCE
	// allocate memory and copy to card cluster  array in which to accumulate center points for the next iteration
	cudaMalloc((void**) &block_clusters_d, 
        num_blocks_perdim * num_blocks_perdim * 
        nclusters * nfeatures * sizeof(float));
	//cudaMemcpy(new_clusters_d, new_centers[0], nclusters*nfeatures*sizeof(float), cudaMemcpyHostToDevice);
#endif

}
/* -------------- allocateMemory() end ------------------- */

/* -------------- deallocateMemory() ------------------- */
/* free host and device memory */
extern "C"
void deallocateMemory()
{
	free(membership_new);
	free(block_new_centers);
	CUDA_CHECK(cudaFree(feature_d));   /* [PORT] CUDA_CHECK */
	CUDA_CHECK(cudaFree(feature_flipped_d));
	CUDA_CHECK(cudaFree(membership_d));

	CUDA_CHECK(cudaFree(clusters_d));
#ifdef BLOCK_CENTER_REDUCE
    cudaFree(block_clusters_d);
#endif
#ifdef BLOCK_DELTA_REDUCE
    cudaFree(block_deltas_d);
#endif
}
/* -------------- deallocateMemory() end ------------------- */



////////////////////////////////////////////////////////////////////////////////
// Program main																  //

int
main( int argc, char** argv) 
{
	// make sure we're running on the big card
    /* [PORT] 原版寫死 cudaSetDevice(1)；改成 -d 參數（預設 0）。setup() 會解析 -d，這裡先掃一次 argv。 */
    for (int a = 1; a + 1 < argc; a++) if (strcmp(argv[a], "-d") == 0) km_device = atoi(argv[a + 1]);
    CUDA_CHECK(cudaSetDevice(km_device));
    CUDA_CHECK(cudaFree(0));   /* [PORT] 先建立 CUDA context，不讓它算進任何計時 */
	// as done in the CUDA start/help document provided
	setup(argc, argv);    
}

//																			  //
////////////////////////////////////////////////////////////////////////////////


/* ------------------- kmeansCuda() ------------------------ */    
extern "C"
int	// delta -- had problems when return value was of float type
kmeansCuda(float  **feature,				/* in: [npoints][nfeatures] */
           int      nfeatures,				/* number of attributes for each point */
           int      npoints,				/* number of data points */
           int      nclusters,				/* number of clusters */
           int     *membership,				/* which cluster the point belongs to */
		   float  **clusters,				/* coordinates of cluster centers */
		   int     *new_centers_len,		/* number of elements in each cluster */
           float  **new_centers				/* sum of elements in each cluster */
		   )
{
	int delta = 0;			/* if point has moved */
	int i,j;				/* counters */


	CUDA_CHECK(cudaSetDevice(km_device));   /* [PORT] 原為 cudaSetDevice(1)；保留每輪呼叫 */

	CUDA_CHECK(cudaEventRecord(km_ev[0]));   /* [PORT] 計時：H2D 開始 */
	/* copy membership (host to device) */
	CUDA_CHECK(cudaMemcpy(membership_d, membership_new, npoints*sizeof(int), cudaMemcpyHostToDevice));

	/* copy clusters (host to device) */
	CUDA_CHECK(cudaMemcpy(clusters_d, clusters[0], nclusters*nfeatures*sizeof(float), cudaMemcpyHostToDevice));
	double km_t_tex = km_now();   /* [PORT] texture 設定是 host 端 API，用 host 計時 */

	/* set up texture */
	/* [PORT] texture reference → texture object。與原版相同：每輪為 3 個陣列各建立一次（含兩個 kernel 根本沒讀的），
	   本輪結束時銷毀（原版重新 bind 會自動取代舊的綁定）。線性記憶體、point filter、非正規化座標，與原版設定相同。
	   注意：1D linear texture 最多 2^27 個元素（cudaDevAttrMaxTexture1DLinearWidth），原版也有同樣限制。 */
	cudaTextureObject_t t_features, t_features_flipped, t_clusters;
	{
		cudaResourceDesc res; cudaTextureDesc td;
		memset(&td, 0, sizeof td);
		td.filterMode = cudaFilterModePoint;
		td.normalizedCoords = 0;
		td.readMode = cudaReadModeElementType;
		memset(&res, 0, sizeof res);
		res.resType = cudaResourceTypeLinear;
		res.res.linear.desc = cudaCreateChannelDesc<float>();
		res.res.linear.devPtr = feature_d;
		res.res.linear.sizeInBytes = (size_t)npoints*nfeatures*sizeof(float);
		CUDA_CHECK(cudaCreateTextureObject(&t_features, &res, &td, NULL));
		res.res.linear.devPtr = feature_flipped_d;
		CUDA_CHECK(cudaCreateTextureObject(&t_features_flipped, &res, &td, NULL));
		res.res.linear.devPtr = clusters_d;
		res.res.linear.sizeInBytes = (size_t)nclusters*nfeatures*sizeof(float);
		CUDA_CHECK(cudaCreateTextureObject(&t_clusters, &res, &td, NULL));
	}
	km_tex_ms += 1e3 * (km_now() - km_t_tex);   /* [PORT] */

	/* copy clusters to constant memory */
	/* [PORT] 字串 symbol "c_clusters" 在 CUDA 5 之後不支援，改傳 symbol 本身。
	   K*D > ASSUMED_NR_CLUSTERS*34 = 1088 時此呼叫會失敗；原版不檢查 → kernel 用舊的／零的群中心，結果錯誤。
	   這裡只警告、不中止，以保留原版行為。 */
	CUDA_WARN(cudaMemcpyToSymbol(c_clusters,clusters[0],nclusters*nfeatures*sizeof(float),0,cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaEventRecord(km_ev[1]));   /* [PORT] 計時：H2D 結束 */


    /* setup execution parameters.
	   changed to 2d (source code on NVIDIA CUDA Programming Guide) */
    dim3  grid( num_blocks_perdim, num_blocks_perdim );
    dim3  threads( num_threads_perdim*num_threads_perdim );
    
	/* execute the kernel */
	CUDA_CHECK(cudaEventRecord(km_ev[2]));   /* [PORT] 計時：kernel 開始 */
    kmeansPoint<<< grid, threads >>>( feature_d,
                                      nfeatures,
                                      npoints,
                                      nclusters,
                                      membership_d,
                                      clusters_d,
									  block_clusters_d,
									  block_deltas_d,
									  t_features, t_features_flipped);   /* [PORT] texture object 參數 */
	CUDA_CHECK(cudaGetLastError());   /* [PORT] */
	CUDA_CHECK(cudaEventRecord(km_ev[3]));   /* [PORT] 計時：kernel 結束 */

	CUDA_CHECK(cudaDeviceSynchronize());   /* [PORT] cudaThreadSynchronize() 已棄用 */

	/* copy back membership (device to host) */
	CUDA_CHECK(cudaMemcpy(membership_new, membership_d, npoints*sizeof(int), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaEventRecord(km_ev[4]));   /* [PORT] 計時：D2H 結束 */
	CUDA_CHECK(cudaEventSynchronize(km_ev[4]));   /* D2H（pageable）本來就是同步的，這裡不會多等 */
	{
		float a, b, d;
		CUDA_CHECK(cudaEventElapsedTime(&a, km_ev[0], km_ev[1]));
		CUDA_CHECK(cudaEventElapsedTime(&b, km_ev[2], km_ev[3]));
		CUDA_CHECK(cudaEventElapsedTime(&d, km_ev[3], km_ev[4]));
		km_h2d_ms += a; km_kernel_ms += b; km_d2h_ms += d;
	}
	CUDA_CHECK(cudaDestroyTextureObject(t_features));   /* [PORT] 對應原版下一輪重新 bind */
	CUDA_CHECK(cudaDestroyTextureObject(t_features_flipped));
	CUDA_CHECK(cudaDestroyTextureObject(t_clusters));
	double km_t_cpu = km_now();   /* [PORT] 計時：CPU 歸約開始 */

#ifdef BLOCK_CENTER_REDUCE
    /*** Copy back arrays of per block sums ***/
    float * block_clusters_h = (float *) malloc(
        num_blocks_perdim * num_blocks_perdim * 
        nclusters * nfeatures * sizeof(float));
        
	cudaMemcpy(block_clusters_h, block_clusters_d, 
        num_blocks_perdim * num_blocks_perdim * 
        nclusters * nfeatures * sizeof(float), 
        cudaMemcpyDeviceToHost);
#endif
#ifdef BLOCK_DELTA_REDUCE
    int * block_deltas_h = (int *) malloc(
        num_blocks_perdim * num_blocks_perdim * sizeof(int));
        
	cudaMemcpy(block_deltas_h, block_deltas_d, 
        num_blocks_perdim * num_blocks_perdim * sizeof(int), 
        cudaMemcpyDeviceToHost);
#endif
    
	/* for each point, sum data points in each cluster
	   and see if membership has changed:
	     if so, increase delta and change old membership, and update new_centers;
	     otherwise, update new_centers */
	delta = 0;
	for (i = 0; i < npoints; i++)
	{		
		int cluster_id = membership_new[i];
		new_centers_len[cluster_id]++;
		if (membership_new[i] != membership[i])
		{
#ifdef CPU_DELTA_REDUCE
			delta++;
#endif
			membership[i] = membership_new[i];
		}
#ifdef CPU_CENTER_REDUCE
		for (j = 0; j < nfeatures; j++)
		{			
			new_centers[cluster_id][j] += feature[i][j];
		}
#endif
	}
	

#ifdef BLOCK_DELTA_REDUCE	
    /*** calculate global sums from per block sums for delta and the new centers ***/    
	
	//debug
	//printf("\t \t reducing %d block sums to global sum \n",num_blocks_perdim * num_blocks_perdim);
    for(i = 0; i < num_blocks_perdim * num_blocks_perdim; i++) {
		//printf("block %d delta is %d \n",i,block_deltas_h[i]);
        delta += block_deltas_h[i];
    }
        
#endif
#ifdef BLOCK_CENTER_REDUCE	
	
	for(int j = 0; j < nclusters;j++) {
		for(int k = 0; k < nfeatures;k++) {
			block_new_centers[j*nfeatures + k] = 0.f;
		}
	}

    for(i = 0; i < num_blocks_perdim * num_blocks_perdim; i++) {
		for(int j = 0; j < nclusters;j++) {
			for(int k = 0; k < nfeatures;k++) {
				block_new_centers[j*nfeatures + k] += block_clusters_h[i * nclusters*nfeatures + j * nfeatures + k];
			}
		}
    }
	

#ifdef CPU_CENTER_REDUCE
	//debug
	/*for(int j = 0; j < nclusters;j++) {
		for(int k = 0; k < nfeatures;k++) {
			if(new_centers[j][k] >	1.001 * block_new_centers[j*nfeatures + k] || new_centers[j][k] <	0.999 * block_new_centers[j*nfeatures + k]) {
				printf("\t \t for %d:%d, normal value is %e and gpu reduced value id %e \n",j,k,new_centers[j][k],block_new_centers[j*nfeatures + k]);
			}
		}
	}*/
#endif

#ifdef BLOCK_CENTER_REDUCE
	for(int j = 0; j < nclusters;j++) {
		for(int k = 0; k < nfeatures;k++)
			new_centers[j][k]= block_new_centers[j*nfeatures + k];		
	}
#endif

#endif

	km_cpu_ms += 1e3 * (km_now() - km_t_cpu);   /* [PORT] 計時：CPU 歸約結束（被關閉的 BLOCK_* 區塊也算在內） */
	return delta;
	
}
/* ------------------- kmeansCuda() end ------------------------ */    

