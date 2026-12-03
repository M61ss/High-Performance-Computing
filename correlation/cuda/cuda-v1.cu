#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>

// Include polybench common header
#include <polybench.h>

// Include benchmark-specific header
// Default data type is double, default size is 1000
#include "cuda.h"

// Array initialization
static void init_array(int m,
					   int n,
					   DATA_TYPE *float_n,
					   DATA_TYPE *data)
{
	int i, j;

	*float_n = 1.2;

	for (i = 0; i < m; i++)
		for (j = 0; j < n; j++)
			data[i * m + j] = ((DATA_TYPE)i * j) / M;
}

// DCE code. Must scan the entire live-out data.
// Can be used also to check the correctness of the output
static void print_array(int m,
						DATA_TYPE *symmat,
					    FILE *output_file)

{
	int i, j, idx;

	for (i = 0; i < m; i++)
		for (j = 0; j < m; j++)
		{
			idx = i * m + j;
			fprintf(output_file, DATA_PRINTF_MODIFIER, symmat[idx]);
			if (idx % 20 == 0)
				fprintf(output_file, "\n");
		}
	fprintf(output_file, "\n");
}

// Kernel to determine mean of column vectors of input data matrix
__global__ void computeMean(int m, int n, DATA_TYPE float_n, DATA_TYPE *data, DATA_TYPE *mean)
{
	int idx = blockDim.x * blockIdx.x + threadIdx.x;

	if (idx < m)
	{
		mean[idx] = 0.0;
		for (int i = 0; i < n; i++)
		{
			mean[idx] += data[i * m + idx];
		}
		mean[idx] /= float_n;
	}
}

// Main computational kernel. The whole function will be timed, including the call and return
__global__ void kernel_correlation(int m, int n,
							   DATA_TYPE float_n,
							   DATA_TYPE *data,
							   DATA_TYPE *symmat,
							   DATA_TYPE *mean,
							   DATA_TYPE *stddev)
{
	int row_idx = blockDim.y * blockIdx.y + threadIdx.y;
	int col_idx = blockDim.x * blockIdx.x + threadIdx.x;
	int global_idx = row_idx * n + col_idx;
	
	DATA_TYPE eps = 0.1f;

	int i, j, j1, j2;

#define sqrt_of_array_cell(x, j) sqrt(x[j])

	// Determine standard deviations of column vectors of data matrix
	for (j = 0; j < _PB_M; j++)
	{
		stddev[j] = 0.0;
		for (i = 0; i < _PB_N; i++)
		{
			int idx = i * _PB_N + j;
			stddev[j] += (data[idx] - mean[j]) * (data[idx] - mean[j]);
		}
		stddev[j] /= float_n;
		stddev[j] = sqrt_of_array_cell(stddev, j);
		// The following in an inelegant but usual way to handle 
		// near-zero std. dev. values, which below would cause a zero-divide
		stddev[j] = stddev[j] <= eps ? 1.0 : stddev[j];
	}

	// Center and reduce the column vectors
	for (i = 0; i < _PB_N; i++)
		for (j = 0; j < _PB_M; j++)
		{
			int idx = i * _PB_N + j;
			data[idx] -= mean[j];
			data[idx] /= sqrt(float_n) * stddev[j];
		}

	// Calculate the m * m correlation matrix
	for (j1 = 0; j1 < _PB_M - 1; j1++)
	{
		int idx = j1 * _PB_M + j1;
		symmat[idx] = 1.0;

		for (j2 = j1 + 1; j2 < _PB_M; j2++)
		{
			idx = j2 * _PB_M + j1;
			symmat[idx] = 0.0;
			for (i = 0; i < _PB_N; i++)
				symmat[idx] += (data[i * _PB_N + j1] * data[i * _PB_N + j2]);
			symmat[idx] = symmat[j1 * _PB_M + j2];
		}
	}

	symmat[(_PB_M - 1) * _PB_M + (_PB_M - 1)] = 1.0;
}

int main(int argc, char **argv)
{
	// Retrieve problem size
	int n = N;
	int m = M;

	// Define vectors' size
	int data_size = n * m * sizeof(DATA_TYPE);
	int symmat_size = m * m * sizeof(DATA_TYPE);
	int mean_size = m * sizeof(DATA_TYPE);
	int stddev_size = m * sizeof(DATA_TYPE);

	// Variable declaration/allocation
	DATA_TYPE float_n;
	DATA_TYPE *data = (float*)malloc(data_size);
	DATA_TYPE *symmat = (float*)malloc(symmat_size);
	DATA_TYPE *mean = (float*)malloc(mean_size);
	DATA_TYPE *stddev = (float*)malloc(stddev_size);

	// Initialize array(s)
	init_array(m, n, &float_n, data);

	// Declare device variables
	DATA_TYPE *data_gpu;
	DATA_TYPE *symmat_gpu;
	DATA_TYPE *mean_gpu;
	DATA_TYPE *stddev_gpu;

	// Alloc device memory
	cudaMalloc((void**)&data_gpu, data_size);
	cudaMalloc((void**)&symmat_gpu, symmat_size);
	cudaMalloc((void**)&mean_gpu, mean_size);
	cudaMalloc((void**)&stddev_gpu, stddev_size);

	// Copy to device
	cudaMemcpy(data_gpu, data, data_size, cudaMemcpyHostToDevice);
	cudaMemcpy(symmat_gpu, symmat, symmat_size, cudaMemcpyHostToDevice);
	cudaMemcpy(mean_gpu, mean, mean_size, cudaMemcpyHostToDevice);
	cudaMemcpy(stddev_gpu, stddev, stddev_size, cudaMemcpyHostToDevice);

	// Check for errors in memory management
	cudaError_t cerr = cudaGetLastError();
	if (cerr != cudaSuccess)
		fprintf(stderr, "%s\n", cudaGetErrorString(cerr));

	// Compose grid and blocks (1D)
	dim3 threadsPerBlock1D(256);
	dim3 blocksPerGrid1D((m + threadsPerBlock1D.x - 1) / threadsPerBlock1D.x);	// mean and stddev are computed reading data BY COLUMN (M)

	// Compose grid and blocks (2D)
	dim3 threadsPerBlock2D(32, 8);		// 256 thread per block
	dim3 blocksPerGrid2D(
		(m + threadsPerBlock2D.x - 1) / threadsPerBlock2D.x, 
		(n + threadsPerBlock2D.y - 1) / threadsPerBlock2D.y
	);

	// Start timer
	polybench_start_instruments;

	// Run kernels
	computeMean<<<blocksPerGrid1D, threadsPerBlock1D>>>(m, n, float_n, data_gpu, mean_gpu);
	//kernel_correlation<<<blocksPerGrid2D, threadsPerBlock2D>>>(m, n, float_n, data_gpu, symmat_gpu, mean_gpu, stddev_gpu);

	// Wait to kernel to finish
	cudaDeviceSynchronize();

	// Stop and print timer
	polybench_stop_instruments;
	polybench_print_instruments;

	// Check for errors in kernel execution
	cerr = cudaGetLastError();
	if (cerr != cudaSuccess)
		fprintf(stderr, "%s\n", cudaGetErrorString(cerr));

	// Copy data to host
	

	// If required, print the output to compare it to the reference
#ifdef CHECK
	FILE *f = fopen("output.txt", "w");
	if (!f)
		printf("Error opening output file.");
	// If symmat is correct, all is right
	print_array(m, symmat, f);
	fclose(f);
#endif

	// Prevent dead-code elimination. All live-out data must be printed
	// by the function call in argument
	polybench_prevent_dce(print_array(m, symmat, stderr));

	// Be clean
	cudaFree(data_gpu);
	cudaFree(symmat_gpu);
	cudaFree(mean_gpu);
	cudaFree(stddev_gpu);
	free(data);
	free(symmat);
	free(mean);
	free(stddev);

	return 0;
}
