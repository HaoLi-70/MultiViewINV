
#pragma once

/*--------------------------------------------------------------------------------*/

#include <stdbool.h>

#include "string_utils.h"
#include "parallel_runtime.h"

/*--------------------------------------------------------------------------------*/

#define NUM_LINES 20
#define NUM_REGIONS 20
#define MAX_VIEWS 20
#define MAX_VIEW_MODEL_PARAMS (4+3*NUM_LINES+2*NUM_REGIONS)
#define MAX_MODEL_PARAMS (3+MAX_VIEWS*(MAX_VIEW_MODEL_PARAMS-3))
#define KEY_REQ(k)  {k,"",false,true}
#define KEY_DEF(k,v){k,v,false,false}

/*--------------------------------------------------------------------------------*/

typedef enum Key_Index{
    KEY_LINES,
    KEY_REGION_GAP,
    KEY_LINE_WINGS,
    KEY_DREAM_MEMORY,
    KEY_SAMPLE_FILE_LIMIT,
    KEY_VERBOSE,
    KEY_DATA_PATH,
    KEY_WAV_PATH,
    KEY_RESULT_PATH,
    KEY_RUN_MODE,
    KEY_SYNTHETIC_PATH,
    KEY_CACHE_PATH,
    KEY_USE_CACHE,
    KEY_SAMPLE_PATH,
    KEY_NCHAINS,
    KEY_BURNIN_GENERATIONS,
    KEY_SAMPLING_GENERATIONS,
    KEY_MAX_PAIR, 
    KEY_NCR,
    KEY_CR_UPDATE,
    KEY_REPLACE_OUTLIER_CHAINS,
    KEY_OUTLIER_REPLACEMENT_GENERATIONS,
    KEY_PROPOSAL_NOISE_UPDATE, 
    KEY_SAMPLE_OUTPUT,
    KEY_ISLAND_SIZE,
    KEY_SOL_BOX,
    KEY_FIELD_FRAME_LONGITUDE,
    KEY_FIELD_FRAME_LATITUDE,
    KEY_FIELD_FRAME_ROTATION,
    KEY_VOIGT_PRECISION,
    KEY_NOISE_MODE,
    KEY_NOISE_LEVEL,
    KEY_BZ_LIMIT,
    KEY_BX_LIMIT,
    KEY_BY_LIMIT,
    KEY_VLOS_LIMIT,
    KEY_DOPPLER_LIMIT,
    KEY_DAMPING_LIMIT,
    KEY_ETA_LIMIT,
    KEY_BETA_LIMIT,
    KEY_INV_BZ,
    KEY_INV_BX,
    KEY_INV_BY,
    KEY_INV_VLOS,
    KEY_INV_DOPPLER,
    KEY_INV_DAMPING,
    KEY_INV_ETA,
    KEY_INV_CONT,
    KEY_INV_BETA,
    KEY_TOTAL
}KEY_INDEX;

typedef enum Noise_Mode{
    NOISE_FROM_INTENSITY1,
    NOISE_FROM_INTENSITY2,
    NOISE_FROM_INTENSITY3,
    NOISE_PER_PIXEL,
    NOISE_GLOBAL
}NOISE_MODE;

typedef enum Run_Mode{
    RUN_INVERT,
    RUN_FORWARD
}RUN_MODE;

/*--------------------------------------------------------------------------------*/

//me_solver.h
typedef struct Struct_Parameter STRUCT_PARA;
typedef struct Struct_Stokes STRUCT_STK;
//dream.h
typedef struct Struct_Dream STRUCT_DREAM;
//profile_io.h
typedef struct Struct_MultiView STRUCT_MULTIVIEW;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Keywords{
  
    char keyword[Key_Length];
    char line[Max_Line_Length];
    bool set, required;

}STRUCT_KEYS;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Cache{

    char magic[4];
    int nx, ny, ncache;
    int x_begin, x_end, y_begin, y_end;

}STRUCT_CACHE;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Subset{

    int coord[2];
    int processed;

}STRUCT_SUBSET;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_View_Input{

    char data_path[Max_Line_Length];
    char wavelength_path[Max_Line_Length];

}STRUCT_VIEW_INPUT;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Inversion_IO{

    char log_path[Max_Line_Length];
    char cache_path[Max_Line_Length]; 
    char result_path[Max_Line_Length]; 
    char synthetic_path[Max_Line_Length];
    char sample_path[Max_Line_Length];
    RUN_MODE run_mode;

    int sol_box[2][2];

    int voigt_precision;

    int counts, nx, ny;

    double *result_buffer;
    double *error_buffer;
    double diagnostics_buffer[3];

    MPI_File sample_file;
    bool sample_file_open;
    int sample_max_count;
    int result_nparams;
    long long sample_header_size, sample_record_size;

    bool use_cache, cache_reused;
    STRUCT_CACHE cache_header;
    int *cache;

}STRUCT_INV_IO;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Config_Document{

    // Key-value text separated by configuration scope.
    char *global;
    char *view_defaults;
    char *views[MAX_VIEWS];
    // Number of validated contiguous [view n] sections.
    int nviews;

}STRUCT_CONFIG_DOC;

/*--------------------------------------------------------------------------------*/

extern int Model_Layout_Init(STRUCT_PARA *params,  STRUCT_STK *stokes,
    STRUCT_MPI *mpi);

extern int RDINPUT_MULTIVIEW(const char filename[], STRUCT_MULTIVIEW *multiview, 
    STRUCT_DREAM *dream, STRUCT_MPI *mpi);

extern void FREE_MULTIVIEW_CONFIG(STRUCT_MULTIVIEW *multiview);

/*--------------------------------------------------------------------------------*/
