#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

static void compute_counts_displs(int total, int parts, int* counts, int* displs, int scale) {
	int base = total / parts;
	int rem = total % parts;
	int offset = 0;
	for (int i = 0; i < parts; i++) {
		int len = base + (i < rem ? 1 : 0);
		counts[i] = len * scale;
		displs[i] = offset * scale;
		offset += len;
	}
}

static void fill_random(double* buf, size_t len) {
	for (size_t i = 0; i < len; i++) {
		buf[i] = ((double)rand() / (double)RAND_MAX) * 2.0 - 1.0;
	}
}

static void matvec_seq(int M, int N, const double* A, const double* x, double* y) {
	for (int i = 0; i < M; i++) {
		double sum = 0.0;
		const double* row = &A[(size_t)i * N];
		for (int j = 0; j < N; j++) {
			sum += row[j] * x[j];
		}
		y[i] = sum;
	}
}

static double max_diff(int n, const double* a, const double* b) {
	double diff = 0.0;
	for (int i = 0; i < n; i++) {
		double d = fabs(a[i] - b[i]);
		if (d > diff) diff = d;
	}
	return diff;
}

// Режим 0: Разбиение по строкам
static double run_row_wise(int M, int N, const double* A, double* x, double* y, int rank, int size) {
	int* sendcounts = malloc(size * sizeof(int));
	int* displs = malloc(size * sizeof(int));
	int* recvcounts = malloc(size * sizeof(int));
	int* rdispls = malloc(size * sizeof(int));
	
	compute_counts_displs(M, size, sendcounts, displs, N);
	compute_counts_displs(M, size, recvcounts, rdispls, 1);
	
	
	int local_m = recvcounts[rank];
	double* local_A = malloc(((size_t)local_m * N + 1) * sizeof(double));
	double* local_y = malloc((local_m + 1) * sizeof(double));
	
	MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE, local_A, sendcounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
	
	MPI_Barrier(MPI_COMM_WORLD);
	double t0 = MPI_Wtime();
	
	MPI_Bcast(x, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	
	for (int i = 0; i < local_m; i++) {
		double sum = 0.0;
		const double* row = &local_A[(size_t)i * N];
		for (int j = 0; j < N; j++) {
			sum += row[j] * x[j];
		}
		local_y[i] = sum;
	}
	MPI_Gatherv(local_y, local_m, MPI_DOUBLE, y, recvcounts, rdispls, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	
	double elapsed = MPI_Wtime() - t0;

	free(local_A);
	free(local_y);
	free(sendcounts);
	free(displs);
	free(recvcounts);
	free(rdispls);
	return elapsed;
}

// Режим 1: Разбиение по столбцам
static double run_col_wise(int M, int N, const double* A, double* x, double* y, int rank, int size) {
	int* sendcounts_A = malloc(size * sizeof(int));
	int* displs_A = malloc(size * sizeof(int));
	int* sendcounts_x = malloc(size * sizeof(int));
	int* displs_x = malloc(size * sizeof(int));

	compute_counts_displs(N, size, sendcounts_A, displs_A, M);
	compute_counts_displs(N, size, sendcounts_x, displs_x, 1);

	int local_n = sendcounts_x[rank];
	double* local_A = malloc(((size_t)local_n * M + 1) * sizeof(double));
	double* local_x = malloc((local_n + 1) * sizeof(double));
	double* partial_y = calloc((size_t)M, sizeof(double));
	double* A_col = NULL;

	if (rank == 0) {
		A_col = malloc((size_t)N * M * sizeof(double));
		for (int i = 0; i < M; i++) {
			for (int j = 0; j < N; j++) {
				A_col[(size_t)j * M + i] = A[(size_t)i * N + j];
			}
		}
	}

	MPI_Scatterv(A_col, sendcounts_A, displs_A, MPI_DOUBLE, local_A, sendcounts_A[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
	free(A_col);

	MPI_Barrier(MPI_COMM_WORLD);
	double t0 = MPI_Wtime();

	MPI_Scatterv(x, sendcounts_x, displs_x, MPI_DOUBLE, local_x, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

	for (int j = 0; j < local_n; j++) {
		double xj = local_x[j];
		const double* col = &local_A[(size_t)j * M];
		for (int i = 0; i < M; i++) {
			partial_y[i] += col[i] * xj;
		}
	}
	
	MPI_Reduce(partial_y, y, M, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
	double elapsed = MPI_Wtime() - t0;
	
	free(local_A);
	free(local_x);
	free(partial_y);
	free(sendcounts_A);
	free(displs_A);
	free(sendcounts_x);
	free(displs_x);
	return elapsed;
}

// Режим 2: Разбиение по блокам (2D-декомпозиция)
static double run_block_wise(int M, int N, const double* A, double* x, double* y, int rank, int size) {
	int dims[2] = {0, 0};
	MPI_Dims_create(size, 2, dims);
	int Pr = dims[0];
	int Pc = dims[1];

	int periods[2] = {0, 0};
	MPI_Comm cart_comm;
	MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

	int coords[2];
	MPI_Cart_coords(cart_comm, rank, 2, coords);
	int my_r = coords[0];
	int my_c = coords[1];

	MPI_Comm row_comm, col_comm;
	MPI_Comm_split(cart_comm, my_r, my_c, &row_comm);
	MPI_Comm_split(cart_comm, my_c, my_r, &col_comm);

	int* row_counts = malloc(Pr * sizeof(int));
	int* row_displs = malloc(Pr * sizeof(int));
	int* col_counts = malloc(Pc * sizeof(int));
	int* col_displs = malloc(Pc * sizeof(int));

	compute_counts_displs(M, Pr, row_counts, row_displs, 1);
	compute_counts_displs(N, Pc, col_counts, col_displs, 1);

	int local_m = row_counts[my_r];
	int local_n = col_counts[my_c];

	double* local_A = malloc(((size_t)local_m * local_n + 1) * sizeof(double));
	double* local_x = malloc((local_n + 1) * sizeof(double));
	double* local_y = calloc((size_t)local_m + 1, sizeof(double));
	double* row_sum_y = (my_c == 0) ? malloc((local_m + 1) * sizeof(double)) : NULL;

	if (rank == 0) {
		for (int r = 0; r < Pr; r++) {
			for (int c = 0; c < Pc; c++) {
				int bm = row_counts[r];
				int bn = col_counts[c];
				int r0 = row_displs[r];
				int c0 = col_displs[c];

				int dest_coords[2] = {r, c};
				int dest_rank;
				MPI_Cart_rank(cart_comm, dest_coords, &dest_rank);

				if (dest_rank == 0) {
					for (int i = 0; i < bm; i++) {
						for (int j = 0; j < bn; j++) {
							local_A[(size_t)i * bn + j] = A[(size_t)(r0 + i) * N + (c0 + j)];
						}  
					}
				}
				else {
					double* tmp = malloc(((size_t)bm * bn + 1) * sizeof(double));
					for (int i = 0; i < bm; i++) {
						for (int j = 0; j < bn; j++) {
							tmp[(size_t)i * bn + j] = A[(size_t)(r0 + i) * N + (c0 + j)];
						}
					}
					MPI_Send(tmp, bm * bn, MPI_DOUBLE, dest_rank, 10, cart_comm);
					free(tmp);
				}
			}
		}
	}
	else {
		MPI_Recv(local_A, local_m * local_n, MPI_DOUBLE, 0, 10, cart_comm, MPI_STATUS_IGNORE);
	}
	
	MPI_Barrier(MPI_COMM_WORLD);
	double t0 = MPI_Wtime();
	
	if (my_r == 0) {
		MPI_Scatterv(x, col_counts, col_displs, MPI_DOUBLE, local_x, local_n, MPI_DOUBLE, 0, row_comm);
	}
	
	MPI_Bcast(local_x, local_n, MPI_DOUBLE, 0, col_comm);
	
	for (int i = 0; i < local_m; i++) {
		double sum = 0.0;
		const double* row = &local_A[(size_t)i * local_n];
		for (int j = 0; j < local_n; j++) {
			sum += row[j] * local_x[j];
		}
		local_y[i] = sum;
	}
	
	MPI_Reduce(local_y, row_sum_y, local_m, MPI_DOUBLE, MPI_SUM, 0, row_comm);
	
	if (my_c == 0) {
		MPI_Gatherv(row_sum_y, local_m, MPI_DOUBLE, y, row_counts, row_displs, MPI_DOUBLE, 0, col_comm);
	}
	
	double elapsed = MPI_Wtime() - t0;
	
	free(local_A);
	free(local_x);
	free(local_y);
	free(row_sum_y);
	free(row_counts);
	free(row_displs);
	free(col_counts);
	free(col_displs);
	MPI_Comm_free(&row_comm);
	MPI_Comm_free(&col_comm);
	MPI_Comm_free(&cart_comm);
	return elapsed;
}

int main(int argc, char* argv[]) {
	MPI_Init(&argc, &argv);

	int rank, size;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

	if (argc < 4 || argc > 5) {
		if (rank == 0) {
			fprintf(stderr, "Использование: %s <M> <N> <mode> [check]\n", argv[0]);
			fprintf(stderr, "mode: 0 -- по строкам, 1 -- по столбцам, 2 -- по блокам\n");
			fprintf(stderr, "check = 1: сверить с последовательным умножением\n");
		}
		MPI_Finalize();
		return 1;
	}
	
	int M = atoi(argv[1]);
	int N = atoi(argv[2]);
	int mode = atoi(argv[3]);
	int check = (argc == 5) ? atoi(argv[4]) : 0;
	
	if (M <= 0 || N <= 0 || mode < 0 || mode > 2) {
		if (rank == 0) {
			fprintf(stderr, "Неверные параметры.\n");
		}
		MPI_Finalize();
		return 1;
	}

	double* A = NULL;
	double* x = malloc((size_t)N * sizeof(double));
	double* y = NULL;

	if (!x) {
		fprintf(stderr, "[Rank %d] Ошибка выделения памяти.\n", rank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	
	if (rank == 0) {
		A = malloc((size_t)M * N * sizeof(double));
		y = malloc((size_t)M * sizeof(double));
		
		if (!A || !y) {
			fprintf(stderr, "Ошибка выделения памяти под матрицу %dx%d.\n", M, N);
			MPI_Abort(MPI_COMM_WORLD, 1);
		}
		srand(42);
		fill_random(A, (size_t)M * N);
		fill_random(x, (size_t)N);
	}

	double local_elapsed = 0.0;
	const char* mode_name = "";

	if (mode == 0) {
		mode_name = "rows";
		local_elapsed = run_row_wise(M, N, A, x, y, rank, size);
	}
	else if (mode == 1) {
		mode_name = "cols";
		local_elapsed = run_col_wise(M, N, A, x, y, rank, size);
	}
	else {
		mode_name = "blocks";
		local_elapsed = run_block_wise(M, N, A, x, y, rank, size);
	}
	
	double max_elapsed = 0.0;
	MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
	
	if (rank == 0) {
		printf("Режим: %s, M = %d, N = %d, процессов = %d\n", mode_name, M, N, size);
		printf("Время вычислений: %.6f секунд\n", max_elapsed);
		
		if (check) {
			double* y_seq = malloc((size_t)M * sizeof(double));
			matvec_seq(M, N, A, x, y_seq);
			printf("Максимальное расхождение с последовательной версией: %.3e\n", max_diff(M, y, y_seq));
			free(y_seq);
		}
		
		FILE* fp = fopen("results_task1.csv", "a");
		if (!fp) {
			perror("Ошибка открытия файла .csv");
		}
		else {
			fseek(fp, 0, SEEK_END);
			if (ftell(fp) == 0) {
				fprintf(fp, "mode,M,N,procs,time\n");
			}
			fprintf(fp, "%s,%d,%d,%d,%.6f\n", mode_name, M, N, size, max_elapsed);
			fclose(fp);
		}
	}

	free(A);
	free(x);
	free(y);
	MPI_Finalize();
	return 0;
}
