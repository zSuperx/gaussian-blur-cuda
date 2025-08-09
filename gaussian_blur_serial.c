#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

uint8_t *blur_function(uint8_t *image, int width, int height, float *kernel, int order) {
    
    uint8_t *result = (uint8_t *)malloc(width * height * sizeof(uint8_t));

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float pixel_total = 0.0;
            for (int j = 0; j < order; j++) {
                for (int i = 0; i < order; i++) {
                    int absx = x - (order/2 - i);
                    int absy = y - (order/2 - j);

                    if (absx < 0) absx = 0;
                    if (absx >= width) absx = width - 1;

                    if (absy < 0) absy = 0;
                    if (absy >= height) absy = height - 1;

                    pixel_total += kernel[j * order + i] * image[absy * width + absx];
                }
            }
            result[y * width + x] = (uint8_t)pixel_total;
        }
    }
    return result;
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
    float coeff = 1.0 / (2 * M_PI * sigma * sigma);
    float *kernel = (float *)malloc(order * order * sizeof(float));
    int x, y;
    for (int i = 0; i < order; i++) {
        for (int j = 0; j < order; j++) {
            x = abs(order/2 - i);
            y = abs(order/2 - j);
            float exp = -(x * x + y * y)/(2 * sigma * sigma);
            kernel[i * order + j] = coeff * pow(M_E, exp);
        }
    }

    
    /* Scan Input PGM File
    */
    char pgm_header[100];
    int width, height, cutoff;

    int ret = fscanf(infile, "%s\n%d %d\n%d\n", pgm_header, &width, &height, &cutoff);
    if (ret != 4) {
        fprintf(stderr, "Error scanning file %s\n", argv[1]);
        goto end;
    }

    printf("Header: %dx%d\n", width, height);
	if (order > width || order > height) {
        fprintf(stderr, "Error: sigma value of %s results in a Kernel larger than the input image.", argv[3]);
        goto end;
    }

    uint8_t *img = (uint8_t *)malloc(height * width * sizeof(uint8_t));
    ret = fread(img, sizeof(uint8_t), height * width, infile);
    if (ret != height * width) {
        fprintf(stderr, "Error writing to file %s\n", argv[2]);
        goto end;
    }
	fprintf(outfile, "P5\n%d %d\n%d\n", width, height, cutoff);

    uint8_t *blurred_image = blur_function(img, width, height, kernel, order);

    fwrite(blurred_image, sizeof(uint8_t), height * width, outfile);


    /* Cleanup
    */
    free(blurred_image);
end:
    free(kernel);
    fclose(infile);
    fclose(outfile);
}