/*
 * Сборка: mpicc task3.c -lm -o task3
 * Запуск: mpiexec -n <процессы> ./task3 <t_end> <файл> [выходной_файл|none]
 * Пример: mpiexec -n 4 ./task3 0.1 input_500.csv
 *         mpiexec -n 4 ./task3 0.1 input_500.csv none
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>

const double G = 6.67430e-11;
const double DT = 0.001;

struct Point {
    double m;
    double x, y, z;
    double Vx, Vy, Vz;
};

struct Force {
    double Fx, Fy, Fz;
};

int point_count;
struct Point* points;
struct Point* local_points;
int comm_sz;
int my_rank;
double t_end;
struct Force* local_forces;
struct Force* total_forces;

int* byte_counts;
int* byte_displs;
int start_i;
int local_count;

FILE* f_out;

void save_step(double t) {
    if (!f_out) return;
    fprintf(f_out, "%f", t);
    for (int i = 0; i < point_count; i++) {
        fprintf(f_out, ", %f, %f", points[i].x, points[i].y);
    }
    fprintf(f_out, "\n");
}

void calc_forces(void) {
    for (int i = 0; i < point_count; i++) {
        local_forces[i].Fx = 0;
        local_forces[i].Fy = 0;
        local_forces[i].Fz = 0;
    }

    // у первых точек пар больше, чем у последних
    // пример для 3 процессов - процесс 0 считает точки 0, 3, 6, а процесс 1 считает 1, 4, 7
    for (int i = my_rank; i < point_count; i += comm_sz) {
        for (int j = i + 1; j < point_count; j++) {
            double dx = points[j].x - points[i].x;
            double dy = points[j].y - points[i].y;
            double dz = points[j].z - points[i].z;

            double dist = sqrt(dx * dx + dy * dy + dz * dz);
            double F = G * points[i].m * points[j].m / (dist * dist);

            double Fx = F * (dx / dist);
            double Fy = F * (dy / dist);
            double Fz = F * (dz / dist);

            // складываем силы в массив текущего процесса
            local_forces[i].Fx += Fx;
            local_forces[i].Fy += Fy;
            local_forces[i].Fz += Fz;

            local_forces[j].Fx -= Fx;
            local_forces[j].Fy -= Fy;
            local_forces[j].Fz -= Fz;
        }
    }

    // сумма сил со всех процессов (по 3 double Fx, Fy, Fz)
    MPI_Allreduce(local_forces, total_forces, point_count * 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

void move_points(void) {
    for (int i = 0; i < local_count; i++) {
        int idx = start_i + i;
        local_points[i] = points[idx];

        // метод Эйлера
        local_points[i].x += local_points[i].Vx * DT;
        local_points[i].y += local_points[i].Vy * DT;
        local_points[i].z += local_points[i].Vz * DT;

        local_points[i].Vx += (total_forces[idx].Fx / local_points[i].m) * DT;
        local_points[i].Vy += (total_forces[idx].Fy / local_points[i].m) * DT;
        local_points[i].Vz += (total_forces[idx].Fz / local_points[i].m) * DT;
    }

    // собираем обновленные точки со всех процессов
    MPI_Allgatherv(local_points, byte_counts[my_rank], MPI_BYTE,
                   points, byte_counts, byte_displs, MPI_BYTE, MPI_COMM_WORLD);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    if (argc < 3) {
        if (my_rank == 0) {
            printf("Использование: %s <t_end> <файл> [выходной_файл|none]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    t_end = strtod(argv[1], NULL);
    char* filename = argv[2];

    if (my_rank == 0) {
        FILE* f = fopen(filename, "r");
        if (!f) {
            perror("Ошибка открытия файла");
            point_count = -1;
        } else {
            fscanf(f, "%d", &point_count);
            points = malloc((size_t) point_count * sizeof(struct Point));
            for (int i = 0; i < point_count; i++) {
                fscanf(f, "%lf %lf %lf %lf %lf %lf %lf",
                       &points[i].m,
                       &points[i].x, &points[i].y, &points[i].z,
                       &points[i].Vx, &points[i].Vy, &points[i].Vz);
            }
            fclose(f);
        }
    }

    MPI_Bcast(&point_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (point_count <= 0) {
        if (my_rank == 0 && points) {
            free(points);
        }
        MPI_Finalize();
        return 1;
    }

    if (my_rank != 0) {
        points = malloc((size_t) point_count * sizeof(struct Point));
    }

    MPI_Bcast(points, point_count * (int) sizeof(struct Point), MPI_BYTE, 0, MPI_COMM_WORLD);

    local_forces = malloc((size_t) point_count * sizeof(struct Force));
    total_forces = malloc((size_t) point_count * sizeof(struct Force));

    byte_counts = malloc((size_t) comm_sz * sizeof(int));
    byte_displs = malloc((size_t) comm_sz * sizeof(int));

    // делим точки по процессам и переводим размеры в байты для передачи структур Point
    int elem_size = (int) sizeof(struct Point);
    int offset = 0;
    for (int i = 0; i < comm_sz; i++) {
        int cnt = point_count / comm_sz;
        if (i < point_count % comm_sz) {
            cnt++;
        }
        byte_counts[i] = cnt * elem_size;
        byte_displs[i] = offset * elem_size;
        if (i == my_rank) {
            start_i = offset;
            local_count = cnt;
        }
        offset += cnt;
    }

    int alloc_count = local_count;
    if (alloc_count < 1) {
        alloc_count = 1;
    }
    local_points = malloc((size_t) alloc_count * sizeof(struct Point));

    // для отключения записи на диск при замерах времени
    if (my_rank == 0) {
        char* out_filename = "output.csv";
        if (argc >= 4) {
            out_filename = argv[3];
        }
        if (strcmp(out_filename, "none") != 0) {
            f_out = fopen(out_filename, "w");
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (double t = 0; t <= t_end; t += DT) {
        if (my_rank == 0) {
            save_step(t);
        }

        calc_forces();
        move_points();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double finish = MPI_Wtime();

    if (my_rank == 0) {
        printf("Время: %f сек\n", finish - start);
        if (f_out) {
            fclose(f_out);
        }
    }

    free(local_points);
    free(byte_counts);
    free(byte_displs);
    free(local_forces);
    free(total_forces);
    free(points);
    MPI_Finalize();

    return 0;
}
