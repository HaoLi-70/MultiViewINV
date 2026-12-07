
#include "inversion_init.h"
#include "logger.h"
#include "profile_io.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        Validated initialization of inversion geometry, dynamic multi-line
        model layout, DREAM memory, numerical tables, and profile buffers.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

static int JOINT_MODEL_LAYOUT_INIT(STRUCT_MULTIVIEW *multiview){

    /*######################################################################
      Purpose:
        Build one DREAM model containing shared magnetic parameters followed
        by every view's non-magnetic parameters.
      Input parameters:
        multiview, validated view-local layouts; called once before sampling.
      Output parameters:
        multiview, with joint_params and per-view joint offsets populated.
      Return:
        0 on success; -1 for allocation failure.
    ######################################################################*/

    STRUCT_PARA *joint = &multiview->joint_params;
    joint->nviews = multiview->nviews;
    joint->view_params = multiview->view_params;
    multiview->model_offset = calloc(multiview->nviews,
        sizeof(*multiview->model_offset));
    if(!multiview->model_offset) return -1;

    const STRUCT_PARA *first = &multiview->view_params[0];
    for(int imodel=0; imodel<3; imodel++){
      memcpy(joint->limits[imodel], first->limits[imodel],
          sizeof(joint->limits[imodel]));
      joint->inv[imodel] = first->inv[imodel];
      joint->value_const[imodel] = first->value_const[imodel];
      joint->kind[imodel] = first->kind[imodel];
      joint->model_view[imodel] = -1;
      joint->model_local[imodel] = imodel;
      if(joint->inv[imodel]) joint->npar++;
    }

    int joint_index = 3;
    for(int iview=0; iview<multiview->nviews; iview++){
      const STRUCT_PARA *local = &multiview->view_params[iview];
      multiview->model_offset[iview] = joint_index;
      for(int imodel=3; imodel<local->nmodel; imodel++){
        int index = joint_index++;
        memcpy(joint->limits[index], local->limits[imodel],
            sizeof(joint->limits[index]));
        joint->inv[index] = local->inv[imodel];
        joint->value_const[index] = local->value_const[imodel];
        joint->kind[index] = local->kind[imodel];
        joint->model_view[index] = iview;
        joint->model_local[index] = imodel;
        if(joint->inv[index]) joint->npar++;
      }
      joint->nlines += local->nlines;
      joint->nregions += local->nregions;
    }

    joint->nmodel = joint_index;

    return 0;
}

/*--------------------------------------------------------------------------------*/

int INIT_INV_MULTIVIEW(STRUCT_MULTIVIEW *multiview, STRUCT_DREAM *dream, 
    STRUCT_MPI *mpi, STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Initialize all view-local synthesis workspaces and the joint DREAM
        parameter layout for one co-registered multi-view inversion.
      Input parameters:
        multiview, parsed views with wavelength grids already loaded.
        dream, validated DREAM controls.
        mpi, MPI execution layout.
      Output parameters:
        multiview, with model offsets, profile workspaces, and result 
          buffers.
        subset, initialized to the first selected spatial pixel.
      Return:
        0 on success; -1 for invalid configuration or allocation failure.
    ######################################################################*/

    STRUCT_INV_IO *input = &multiview->inversion_io;
    const bool invert = input->run_mode == RUN_INVERT;
    
    if(input->nx < 1 || input->ny < 1) return -1;

    for(int iview=0; iview<multiview->nviews; iview++){
      STRUCT_STK *stokes = &multiview->stokes[iview];
      STRUCT_PARA *params = &multiview->view_params[iview];
      if(Model_Layout_Init(params, stokes, mpi) != 0
          || Spectral_Lines_Init(stokes, params) != 0) return -1;

      size_t profile_bytes = stokes->profile_count*sizeof(double);

      if(invert){
        if(!stokes->profile) stokes->profile = malloc(profile_bytes);
        if(stokes->noise_mode == NOISE_PER_PIXEL && !stokes->noise)
          stokes->noise = malloc(profile_bytes);
        if(!stokes->profile
            || (stokes->noise_mode == NOISE_PER_PIXEL && !stokes->noise))
          return -1;
      }

      if(!mpi->is_master){
        if(Faddeeva_init(&stokes->faddeeva) != 0) return -1;
        stokes->synthetic = malloc(profile_bytes);
        if(invert) stokes->inv_noise = malloc(profile_bytes);
        if(!stokes->synthetic || (invert && !stokes->inv_noise)) return -1;
      }
    }

    if(JOINT_MODEL_LAYOUT_INIT(multiview) != 0) return -1;
    STRUCT_PARA *joint = &multiview->joint_params;

    if(invert && joint->npar < 1) return -1;

    if(invert && !mpi->is_master){
      int max_generations = dream->burnin_generations+1
          > dream->sampling_generations ? dream->burnin_generations+1
          : dream->sampling_generations;
      int history_size = max_generations < DREAM_HISTORY_MAX
          ? max_generations : DREAM_HISTORY_MAX;
      double estimated_bytes = (double)history_size
          *mpi->total_chains*(joint->npar+1)
          *sizeof(double);
      if(estimated_bytes > dream->max_memory_gb*1024.0*1024.0*1024.0){
        if(mpi->island_rank == 0){
          snprintf(message_buffer, sizeof(message_buffer),
              "Estimated chain-history memory %.3Lf GiB exceeds %.3f "
              "GiB per rank.\n", estimated_bytes/(1024.0*1024.0*1024.0), 
              dream->max_memory_gb);
          LOG_ERROR(ERR_LVL_ERROR, "INIT_INV_MULTIVIEW", message_buffer);
        }
        return -1;
      }
    }

    input->cache_header.nx = input->sol_box[0][1]-input->sol_box[0][0]+1;
    input->cache_header.ny = input->sol_box[1][1]-input->sol_box[1][0]+1;
    
    int pixel_count = input->cache_header.nx
        *input->cache_header.ny;

    if(pixel_count < 1 || pixel_count > INT_MAX) return -1;

    input->counts = pixel_count;
    input->cache_header.ncache = input->counts;
    input->result_nparams = joint->nmodel;
    input->result_buffer = calloc((size_t)joint->nmodel+1,
        sizeof(*input->result_buffer));
    if(invert) input->error_buffer = calloc((size_t)joint->nmodel*2,
        sizeof(*input->error_buffer));
    if(!input->result_buffer || (invert && !input->error_buffer)) return -1;

    subset->processed = 0;
    subset->coord[0] = input->sol_box[0][0];
    subset->coord[1] = input->sol_box[1][0];
    return 0;
}

/*--------------------------------------------------------------------------------*/
