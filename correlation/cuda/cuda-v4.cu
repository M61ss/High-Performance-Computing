#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <iostream>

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
__global__ void computeMean(int m, int n, size_t data_pitch, DATA_TYPE float_n, DATA_TYPE *__restrict__ data, DATA_TYPE *__restrict__ mean)
{
	int idx = blockDim.x * blockIdx.x + threadIdx.x;

	if (idx < m)
	{
		mean[idx] = 0.0;
		for (int i = 0; i < n; i++)
		{
			mean[idx] += data[i * data_pitch + idx];
		}
		mean[idx] /= float_n;
	}
}

// Kernel to determine standard deviations of column vectors of data matrix
__global__ void computeStddev(int m, int n, size_t data_pitch, DATA_TYPE float_n, DATA_TYPE *__restrict__ data, DATA_TYPE *__restrict__ mean, DATA_TYPE *__restrict__ stddev)
{
	int idx = blockDim.x * blockIdx.x + threadIdx.x;

	DATA_TYPE eps = 0.1f;

	if (idx < m)
	{
		stddev[idx] = 0.0;
		for (int i = 0; i < n; i++)
		{
			int data_idx = i * data_pitch + idx;
			stddev[idx] += (data[data_idx] - mean[idx]) * (data[data_idx] - mean[idx]);
		}
		stddev[idx] /= float_n;
		stddev[idx] = sqrt(stddev[idx]);
		stddev[idx] = stddev[idx] <= eps ? 1.0 : stddev[idx];
	}
}

// Kernel to center and reduce the column vectors
__global__ void normalizeData(int m, int n, size_t data_pitch, DATA_TYPE float_n, DATA_TYPE *__restrict__ data, DATA_TYPE *__restrict__ mean, DATA_TYPE *__restrict__ stddev)
{
	int row_idx = blockDim.y * blockIdx.y + threadIdx.y;
	int col_idx = blockDim.x * blockIdx.x + threadIdx.x;
	int global_idx = row_idx * data_pitch + col_idx;

	if (row_idx < n && col_idx < m)
	{
		data[global_idx] -= mean[col_idx];
		data[global_idx] /= sqrt(float_n) * stddev[col_idx];
	}
}

// Kernel to calculate the m * m correlation matrix computing only the lower triangle
__global__ void computeCorrelation(int m, int n, size_t data_pitch, size_t symmat_pitch, DATA_TYPE *__restrict__ data, DATA_TYPE *__restrict__ mean, DATA_TYPE *__restrict__ stddev, DATA_TYPE *__restrict__ symmat)
{
	int row_idx = blockDim.y * blockIdx.y + threadIdx.y;
	int col_idx = blockDim.x * blockIdx.x + threadIdx.x;
	int global_idx = row_idx * symmat_pitch + col_idx;

	if (row_idx == col_idx)
	{
		symmat[global_idx] = 1.0;
	}
	else if (row_idx < n && col_idx < m && col_idx < row_idx)
	{
		symmat[global_idx] = 0.0;
		for (int i = 0; i < n; i++)
			symmat[global_idx] += (data[i * data_pitch + row_idx] * data[i * data_pitch + col_idx]);
	}
}

// Kernel to fill the m * m correlation matrix filling the upper triangle
__global__ void fillSymmat(int m, int n, size_t symmat_pitch, DATA_TYPE *__restrict__ symmat)
{
	int row_idx = blockDim.y * blockIdx.y + threadIdx.y;
	int col_idx = blockDim.x * blockIdx.x + threadIdx.x;
	int global_idx = row_idx * symmat_pitch + col_idx;
	int symmetric_idx = col_idx * symmat_pitch + row_idx;

	if (row_idx < n && col_idx < m && col_idx > row_idx)
	{
		symmat[global_idx] = symmat[symmetric_idx];
	}
}

int main(int argc, char **argv)
{
	// Trick to force runtime loading before timer starts (needed to separate execution time and operative time)
	cudaFree(0);

	// Get operating start time
	auto operating_start = std::chrono::high_resolution_clock::now();

	// Retrieve problem size
	int n = N;
	int m = M;

	// Define vectors' size
	int data_size = n * m * sizeof(DATA_TYPE);
	int symmat_size = m * m * sizeof(DATA_TYPE);
	int mean_size = m * sizeof(DATA_TYPE);
	int stddev_size = m * sizeof(DATA_TYPE);

	// Declare host variables
	DATA_TYPE float_n;
	DATA_TYPE *data;
	DATA_TYPE *symmat;
	DATA_TYPE *mean;
	DATA_TYPE *stddev;

	// Alloc host memory
	cudaMallocHost((void **)&data, data_size);
	cudaMallocHost((void **)&symmat, symmat_size);
	cudaMallocHost((void **)&mean, mean_size);
	cudaMallocHost((void **)&stddev, stddev_size);

	// Initialize array(s)
	init_array(m, n, &float_n, data);

	// Declare device variables
	DATA_TYPE *data_gpu;
	DATA_TYPE *symmat_gpu;
	DATA_TYPE *mean_gpu;
	DATA_TYPE *stddev_gpu;

	// Alloc device memory
	size_t data_pitch, symmat_pitch;
	cudaMallocPitch((void **)&data_gpu, &data_pitch, m * sizeof(DATA_TYPE), n);
	cudaMallocPitch((void **)&symmat_gpu, &symmat_pitch, m * sizeof(DATA_TYPE), m);
	cudaMalloc((void **)&mean_gpu, mean_size);
	cudaMalloc((void **)&stddev_gpu, stddev_size);

	// Copy data to device
	cudaMemcpy2D(data_gpu, data_pitch, data, m * sizeof(DATA_TYPE), m * sizeof(DATA_TYPE), n, cudaMemcpyHostToDevice);

	// Check for errors in memory management
	cudaError_t cerr = cudaGetLastError();
	if (cerr != cudaSuccess)
		fprintf(stderr, "%s\n", cudaGetErrorString(cerr));

	// Compose grid and blocks (1D)
	dim3 threadsPerBlock1D(512);
	dim3 blocksPerGrid1D((m + threadsPerBlock1D.x - 1) / threadsPerBlock1D.x); // mean and stddev are computed reading data BY COLUMN (data_pitch)

	// Compose grid and blocks (2D)
	dim3 threadsPerBlock2D(32, 16);
	dim3 blocksPerGrid2D(
		(m + threadsPerBlock2D.x - 1) / threadsPerBlock2D.x,
		(n + threadsPerBlock2D.y - 1) / threadsPerBlock2D.y);

	// Get kernels start time
	auto kernels_start = std::chrono::high_resolution_clock::now();

	// Run kernels
	computeMean<<<blocksPerGrid1D, threadsPerBlock1D>>>(m, n, data_pitch / sizeof(DATA_TYPE), float_n, data_gpu, mean_gpu);
	computeStddev<<<blocksPerGrid1D, threadsPerBlock1D>>>(m, n, data_pitch / sizeof(DATA_TYPE), float_n, data_gpu, mean_gpu, stddev_gpu);
	normalizeData<<<blocksPerGrid2D, threadsPerBlock2D>>>(m, n, data_pitch / sizeof(DATA_TYPE), float_n, data_gpu, mean_gpu, stddev_gpu);
	computeCorrelation<<<blocksPerGrid2D, threadsPerBlock2D>>>(m, n, data_pitch / sizeof(DATA_TYPE), symmat_pitch / sizeof(DATA_TYPE), data_gpu, mean_gpu, stddev_gpu, symmat_gpu);
	fillSymmat<<<blocksPerGrid2D, threadsPerBlock2D>>>(m, n, symmat_pitch / sizeof(DATA_TYPE), symmat_gpu);

	// Wait to kernel to finish
	cudaDeviceSynchronize();

	// Compute kernels execution time
	auto kernels_end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double, std::milli> kernels_elapsed_time = kernels_end - kernels_start;
	std::cout << "Kernels execution time:\t" << kernels_elapsed_time.count() << " ms\n";

	// Check for errors in kernel execution
	cerr = cudaGetLastError();
	if (cerr != cudaSuccess)
		fprintf(stderr, "%s\n", cudaGetErrorString(cerr));

	// Copy data to host
	cudaMemcpy2D(data, m * sizeof(DATA_TYPE), data_gpu, data_pitch, m * sizeof(DATA_TYPE), n, cudaMemcpyDeviceToHost);
	cudaMemcpy(mean, mean_gpu, mean_size, cudaMemcpyDeviceToHost);
	cudaMemcpy(stddev, stddev_gpu, stddev_size, cudaMemcpyDeviceToHost);
	cudaMemcpy2D(symmat, m * sizeof(DATA_TYPE), symmat_gpu, symmat_pitch, m * sizeof(DATA_TYPE), m, cudaMemcpyDeviceToHost);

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
	cudaFreeHost(data);
	cudaFreeHost(symmat);
	cudaFreeHost(mean);
	cudaFreeHost(stddev);

	// Compute global execution time
	auto global_end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double, std::milli> global_elapsed_time = global_end - operating_start;
	std::cout << "Total operating time:\t" << global_elapsed_time.count() << " ms\n";

	return 0;
}
