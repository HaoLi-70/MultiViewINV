
#pragma once

/*--------------------------------------------------------------------------------*/

#include <stdbool.h>

#include "allocation.h"
#include "parallel_runtime.h"
#include "me_solver.h"

/*--------------------------------------------------------------------------------*/

#define DREAM_HISTORY_MAX 3001
#define DREAM_PSRF_START 2000

/*--------------------------------------------------------------------------------*/

typedef enum Sample_Output_Mode{
    SAMPLE_OUTPUT_NONE,
    SAMPLE_OUTPUT_MAGNETIC,
    SAMPLE_OUTPUT_ALL
}SAMPLE_OUTPUT_MODE;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Dream{

    STRUCT_TENSOR chains;
    STRUCT_MATRIX likelihood;
    
    int nchains, nparams, burnin_generations, sampling_generations;
    int max_pairs, ncr, history_size;
    int retained_generations;
    int best_generation, best_chain;
    int work_ncr, work_nparams;
    double max_memory_gb, max_sample_file_gb;
    bool update_crossover, update_proposal_noise;
    bool replace_outlier_chains;
    int outlier_replacement_generations;
    SAMPLE_OUTPUT_MODE sample_output;

    int *jump_dims;
    double *diff, *scale_noise, *additive_noise;

    double *crossover, *probabilities, *delta, *delta_total, *delta_sum;
    int *counts, *counts_total, *counts_sum;

}STRUCT_DREAM;

/*--------------------------------------------------------------------------------*/

//input_reader.h
typedef struct Struct_Inversion_IO STRUCT_INV_IO;
typedef struct Struct_Subset STRUCT_SUBSET;
//profile_io.h
typedef struct Struct_MultiView STRUCT_MULTIVIEW;

/*--------------------------------------------------------------------------------*/

extern int DREAM(STRUCT_MPI *mpi, STRUCT_DREAM *dream, STRUCT_PARA *params, 
    STRUCT_MULTIVIEW *multiview, STRUCT_INV_IO *input,
    const STRUCT_SUBSET *subset);

extern int INIT_DREAM(STRUCT_MPI *mpi, STRUCT_DREAM *dream,  STRUCT_PARA *params, 
    STRUCT_MULTIVIEW *multiview);

extern int Free_Dream(STRUCT_DREAM *dream);

/*--------------------------------------------------------------------------------*/
