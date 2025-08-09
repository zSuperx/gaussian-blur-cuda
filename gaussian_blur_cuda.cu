#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#define cuda_check(ret) _cuda_check((ret), __FILE__, __LINE__)
inline void _cuda_check(cudaError_t ret, const char *file, int line) {
	if (ret != cudaSuccess) {
		fprintf(stderr, "CudaErr: %s (%s:%d)\n", cudaGetErrorString(ret), file, line);
		exit(1);
	}
}

__global__ void blur_x(uint8_t *image, float* intermediate, float *kernel, int order, int width, int height) {
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	
	if (x >= width || y >= height) return;

	float pixel_total = 0.0;
	for (int i = 0; i < order; i++) {
		
		int absx = x - (order/2 - i);

		if (absx < 0) absx = 0;
		if (absx >= width) absx = width - 1;

		pixel_total += kernel[i] * image[y * width + absx];
	}
	intermediate[y * width + x] = pixel_total;
}

__global__ void blur_y(float *intermediate, uint8_t* result_d, float *kernel, int order, int width, int height) {
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	
	if (x >= width || y >= height) return;

	float pixel_total = 0.0;
	for (int i = 0; i < order; i++) {
		
		int absy = y - (order/2 - i);

		if (absy < 0) absy = 0;
		if (absy >= height) absy = height - 1;

		pixel_total += kernel[i] * intermediate[absy * width + x];
	}
	result_d[y * width + x] = (uint8_t)pixel_total;
}


uint8_t *blur_function(uint8_t *image_h, int width, int height, float *kernel_h, int order) {
	
	uint8_t *result_h = (uint8_t *)malloc(width * height * sizeof(uint8_t));

	uint8_t *result_d;
	float *intermediate;
	uint8_t *image_d;
	float *kernel_d;

	dim3 block_dim(16, 16);
	dim3 grid_dim((int)ceil(width / 16.0), (int)ceil(height / 16.0));

	cuda_check(cudaMalloc(&result_d, width * height * sizeof(uint8_t)));
	cuda_check(cudaMalloc(&intermediate, width * height * sizeof(float)));
	cuda_check(cudaMalloc(&image_d, width * height * sizeof(uint8_t)));
	cuda_check(cudaMalloc(&kernel_d, order * sizeof(float)));

	cuda_check(cudaMemcpy(image_d, image_h, width * height * sizeof(uint8_t), cudaMemcpyHostToDevice));
	cuda_check(cudaMemcpy(kernel_d, kernel_h, order * sizeof(float), cudaMemcpyHostToDevice));

	blur_x<<<grid_dim, block_dim>>>(image_d, intermediate, kernel_d, order, width, height);
	blur_y<<<grid_dim, block_dim>>>(intermediate, result_d, kernel_d, order, width, height);

	cuda_check(cudaMemcpy(result_h, result_d, width * height * sizeof(uint8_t), cudaMemcpyDeviceToHost));

	cuda_check(cudaFree(result_d));
	cuda_check(cudaFree(intermediate));
	cuda_check(cudaFree(image_d));
	cuda_check(cudaFree(kernel_d));

	return result_h;
}


int main(int argc, char* argv[]) {

	/* Parse CLI Arguments
	*/    
	if (argc != 4) {
		fprintf(stderr, "Usage: %s <input_pgm> <output_pgm> <sigma>\n", argv[0]);
	exit(1);
	}

	FILE *infile = fopen(argv[1], "rb");
	FILE *outfile = fopen(argv[2], "wb");

	float sigma = atof(argv[3]);
	int order = (int)ceil(6 * sigma);
	if (order % 2 == 0) order++;

	/* Build Gaussian Kernel
	*/
	float coeff = 1.0 / (sqrt(2 * M_PI) * sigma);
	float *kernel = (float *)malloc(order * sizeof(float));

	int x;
	for (int i = 0; i < order; i++) {
		x = abs(order/2 - i);
		float exp = -(x * x)/(2 * sigma * sigma);
		kernel[i] = coeff * pow(M_E, exp);
	}


	/* Scan Input PGM File
	*/
	char pgm_header[100];
	int width, height, cutoff;

	int ret = fscanf(infile, "%s\n%d %d\n%d\n", pgm_header, &width, &height, &cutoff);
	if (ret != 4) {
		fprintf(stderr, "Error scanning file %s\n", argv[1]);
		exit(1);
	}


	uint8_t *img = (uint8_t *)malloc(height * width * sizeof(uint8_t));
	ret = fread(img, sizeof(uint8_t), height * width, infile);
	if (ret != height * width) {
		fprintf(stderr, "Error writing to file %s\n", argv[2]);
		exit(1);
	}
	fprintf(outfile, "P5\n%d %d\n%d\n", width, height, cutoff);

	uint8_t *blurred_image = blur_function(img, width, height, kernel, order);

	fwrite(blurred_image, sizeof(uint8_t), height * width, outfile);


	/* Cleanup
	*/
	free(blurred_image);
	free(kernel);
	fclose(infile);
	fclose(outfile);
}