
#include "sample_analysis.h"
#include "chain_statistics.h"
#include "logger.h"
#include "profile_io.h"
#include "sorting.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

#define SAMPLE_MAGIC "SMPL"
#define SAMPLE_MAGIC_SIZE 4
#define SAMPLE_META_OFFSET (7+MAX_MODEL_PARAMS)
#define SAMPLE_VIEW_OFFSET (SAMPLE_META_OFFSET+7)
#define SAMPLE_HEADER_INTS (SAMPLE_VIEW_OFFSET+2*MAX_VIEWS)
#define SAMPLE_RECORD_INTS 3

_Static_assert(sizeof(int) == 4 && sizeof(float) == 4,
    "Sample format requires 4-byte int and float");

/*--------------------------------------------------------------------------------*/

static bool SAMPLE_PARAM_SELECTED(const STRUCT_DREAM *dream, 
    const STRUCT_PARA *params, int model_idx){

    /*######################################################################
      Purpose:
        Determine whether one model parameter is selected for sample output.
      Input parameters:
        dream, configured sample-output mode.
        params, model-parameter metadata.
        model_idx, model parameter index to test.
      Return:
        true when the parameter should be written; false otherwise.
    ######################################################################*/

    return dream->sample_output == SAMPLE_OUTPUT_ALL 
        || (dream->sample_output == SAMPLE_OUTPUT_MAGNETIC 
          && params->kind[model_idx] <= PARAM_B2);
}

/*--------------------------------------------------------------------------------*/

static long long SAMPLE_RECORD_OFFSET(const STRUCT_INV_IO *input, 
    const STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Calculate the byte offset of one pixel record in the sample file.
      Input parameters:
        input, sample-file layout and inversion-box metadata.
        subset, coordinates of the current pixel.
      Return:
        Byte offset from the beginning of the sample file.
    ######################################################################*/

    long long pixel_index = (long long)(subset->coord[1] 
        -input->sol_box[1][0])*input->cache_header.nx 
        +subset->coord[0]-input->sol_box[0][0];

    return input->sample_header_size+pixel_index*input->sample_record_size;

}

/*--------------------------------------------------------------------------------*/

int SAMPLE_FILE_INIT(STRUCT_INV_IO *input, STRUCT_PARA *params, 
    STRUCT_DREAM *dream, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Create or validate the shared fixed-record sample file.
      Input parameters:
        input, paths, image dimensions, and cache-reuse state.
        params, model layout and parameter-selection metadata.
        dream, sample-output and history controls.
        mpi, MPI communicators and chain dimensions.
      Output parameters:
        input, populated sample-file layout and open file handle.
      Return:
        0 on success; -1 for an invalid layout or I/O failure.
    ######################################################################*/

    if(dream->sample_output == SAMPLE_OUTPUT_NONE) return 0;

    int noutput = 0;
    int indices[MAX_MODEL_PARAMS];
    for(int imodel=0; imodel<params->nmodel; imodel++){
      if(params->inv[imodel] 
          && SAMPLE_PARAM_SELECTED(dream, params, imodel)){
        indices[noutput++] = imodel;
      }
    }

    int max_chains = mpi->total_chains;
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &max_chains, 1,
        MPI_INT, MPI_MAX, mpi->world_comm), "find maximum chain count");
    int sample_generations = dream->sampling_generations;
    if(max_chains < 1 || sample_generations < 1
        || max_chains > INT_MAX/sample_generations){
      return -1;
    }
    input->sample_max_count = sample_generations*max_chains;
    input->sample_header_size = (long long)SAMPLE_HEADER_INTS*sizeof(int);
    long long sample_bytes = ((long long)noutput+1)*sizeof(float);
    if(input->sample_max_count 
        > (LLONG_MAX-SAMPLE_RECORD_INTS*(long long)sizeof(int)) 
          /sample_bytes){
      return -1;
    }
    input->sample_record_size = SAMPLE_RECORD_INTS*(long long)sizeof(int) 
        +sample_bytes*input->sample_max_count;
    if(input->counts > 0 && input->sample_record_size 
        > (LLONG_MAX-input->sample_header_size)/input->counts){
      return -1;
    }
    long double estimated_bytes = input->sample_header_size
        +(long double)input->counts*input->sample_record_size;
    long double estimated_gib = estimated_bytes
        /(1024.0*1024.0*1024.0);
    if(!isfinite(dream->max_sample_file_gb)
        || estimated_gib > dream->max_sample_file_gb){
      if(mpi->world_rank == 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "Estimated sample file size is %.6Lf GiB, exceeding "
            "max_sample_file_gb=%.6g. Reduce sampling_generations, chains, "
            "pixels, or output parameters.\n", estimated_gib,
            dream->max_sample_file_gb);
        LOG_ERROR(ERR_LVL_ERROR, "SAMPLE_FILE_INIT", message_buffer);
      }
      return -1;
    }

    int header[SAMPLE_HEADER_INTS] = {0};
    memcpy(header, SAMPLE_MAGIC, SAMPLE_MAGIC_SIZE);
    header[1] = input->cache_header.nx;
    header[2] = input->cache_header.ny;
    header[3] = noutput;
    header[4] = input->sample_max_count;
    header[5] = 32;
    header[6] = params->nmodel;
    for(int i=0; i<noutput; i++) header[7+i] = indices[i];
    header[SAMPLE_META_OFFSET] = input->sol_box[0][0];
    header[SAMPLE_META_OFFSET+1] = input->sol_box[0][1];
    header[SAMPLE_META_OFFSET+2] = input->sol_box[1][0];
    header[SAMPLE_META_OFFSET+3] = input->sol_box[1][1];
    header[SAMPLE_META_OFFSET+4] = params->nlines;
    header[SAMPLE_META_OFFSET+5] = params->nregions;
    header[SAMPLE_META_OFFSET+6] = params->nviews > 0 ? params->nviews : 1;
    /* Store (line count, region count) for each view in model order. */
    for(int view=0; view<header[SAMPLE_META_OFFSET+6]; view++){
      const STRUCT_PARA *view_params = params->view_params
          ? &params->view_params[view] : params;
      header[SAMPLE_VIEW_OFFSET+2*view] = view_params->nlines;
      header[SAMPLE_VIEW_OFFSET+2*view+1] = view_params->nregions;
    }

    int file_exists = 0;
    if(mpi->world_rank == 0) file_exists = FILE_EXIST(input->sample_path);
    MPI_REQUIRE_SUCCESS(MPI_Bcast(&file_exists, 1, MPI_INT, 0,
        mpi->world_comm), "broadcast sample file existence");
    if(input->cache_reused && !file_exists){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_WARNING, "SAMPLE_FILE_INIT",
          "cached results require the existing sample file; "
          "restore it or rerun with use_cache = NO.\n");
      return -1;
    }
    int status = MPI_File_open(mpi->world_comm, input->sample_path, 
        MPI_MODE_CREATE|MPI_MODE_RDWR, MPI_INFO_NULL, &input->sample_file);

    MPI_REQUIRE_SUCCESS(status, "open shared sample file");
    input->sample_file_open = true;
    int io_status = 0;
    MPI_Offset expected_size = (MPI_Offset)input->sample_header_size 
        +(MPI_Offset)input->counts*input->sample_record_size;
    if(!input->cache_reused){
      int truncate_status = MPI_File_set_size(input->sample_file, 0);
      int resize_status = MPI_File_set_size(input->sample_file, expected_size);
      if(truncate_status != MPI_SUCCESS || resize_status != MPI_SUCCESS){
        io_status = -1;
      }
      if(mpi->world_rank == 0){
        if(MPI_File_write_at(input->sample_file, 0, header, 
            SAMPLE_HEADER_INTS, MPI_INT, MPI_STATUS_IGNORE) != MPI_SUCCESS){
          io_status = -1;
        }
      }
    }else{
      int disk_header[SAMPLE_HEADER_INTS] = {0};
      if(mpi->world_rank == 0){
        if(MPI_File_read_at(input->sample_file, 0, disk_header, 
            SAMPLE_HEADER_INTS, MPI_INT, MPI_STATUS_IGNORE) != MPI_SUCCESS){
          disk_header[0] = 0;
        }
      }
      MPI_REQUIRE_SUCCESS(MPI_Bcast(disk_header, SAMPLE_HEADER_INTS, MPI_INT,
          0, mpi->world_comm), "broadcast sample header");
      MPI_Offset disk_size = 0;
      if(MPI_File_get_size(input->sample_file, &disk_size) != MPI_SUCCESS){
        io_status = -1;
      }
      if(memcmp(disk_header, header, sizeof(header)) != 0 
          || disk_size != expected_size){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_WARNING, 
            "SAMPLE_FILE_INIT", "sample file is inconsistent with this run.\n");
        io_status = -1;
      }
    }
    if(input->cache_reused && io_status == 0 && mpi->world_rank == 0){
      fitsfile *result = NULL;
      int fits_status = 0;
      for(int pixel=0; pixel<input->counts; pixel++){
        if(!input->cache[pixel]) continue;
        int record[3] = {0}, count = 0;
        MPI_Status read_status;
        MPI_Offset offset = input->sample_header_size
            +(MPI_Offset)pixel*input->sample_record_size;
        if(MPI_File_read_at(input->sample_file, offset, record, 3, MPI_INT,
            &read_status) != MPI_SUCCESS){ io_status = -1; break; }
        MPI_REQUIRE_SUCCESS(MPI_Get_count(&read_status, MPI_INT, &count),
            "check sample record length");
        bool valid = count == 3 && record[2] > 0 && record[2] <= max_chains
            && record[0] == 1 && record[1] == sample_generations*record[2];
        if(!valid && count == 3 && record[0] == 0 && record[1] == 0
            && record[2] > 0 && record[2] <= max_chains){
          if(!result) fits_open_file(&result, input->result_path, READONLY,
              &fits_status);
          double values[MAX_MODEL_PARAMS+1], null_value = NAN;
          int any_null = 0;
          long first[3] = {1, pixel%input->cache_header.nx+1,
              pixel/input->cache_header.nx+1};
          if(!fits_status) fits_read_pix(result, TDOUBLE, first, params->nmodel+1,
              &null_value, values, &any_null, &fits_status);
          valid = fits_status == 0;
          for(int i=0; valid && i<=params->nmodel; i++) valid = values[i] == 0.0;
        }
        if(!valid){
          snprintf(message_buffer, sizeof(message_buffer),
              "cached pixel %d has an inconsistent sample record; "
              "rerun with use_cache = NO.\n", pixel);
          LOG_ERROR(ERR_LVL_WARNING, "SAMPLE_FILE_INIT", message_buffer);
          io_status = -1;
          break;
        }
      }
      if(CLOSE_FITS_FILE(&result) != 0) io_status = -1;
    }
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &io_status, 1, MPI_INT,
        MPI_MIN, mpi->world_comm), "synchronize sample initialization");
    if(io_status != 0){
      if(MPI_File_close(&input->sample_file) != MPI_SUCCESS) io_status = -1;
      input->sample_file_open = false;
      return -1;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

int SAMPLE_RECORD_RESET(STRUCT_INV_IO *input, STRUCT_DREAM *dream, 
    STRUCT_MPI *mpi, const STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Mark the current pixel sample record as incomplete before inversion.
      Input parameters:
        input, open sample file and record layout.
        dream, configured sample-output mode.
        mpi, MPI island communicator and local rank.
        subset, coordinates of the current pixel.
      Return:
        0 on success or when sample output is disabled; -1 on I/O failure.
    ######################################################################*/

    if(dream->sample_output == SAMPLE_OUTPUT_NONE) return 0;
    if(!input->sample_file_open) return -1;

    int io_status = 0;
    if(mpi->island_rank == 0){
      int record_header[SAMPLE_RECORD_INTS] = {0, 0, mpi->total_chains};
      long long offset = SAMPLE_RECORD_OFFSET(input, subset);
      if(MPI_File_write_at(input->sample_file, (MPI_Offset)offset, 
          record_header, SAMPLE_RECORD_INTS, MPI_INT, MPI_STATUS_IGNORE) 
          != MPI_SUCCESS){
        io_status = -1;
      }
    }
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(&io_status, 1, MPI_INT, 0,
          mpi->island_comm), "broadcast sample I/O status");
    }
    return io_status;
}

/*--------------------------------------------------------------------------------*/

int SAMPLE_WRITE_BLOCK(STRUCT_INV_IO *input, STRUCT_DREAM *dream,
    STRUCT_PARA *params, STRUCT_MPI *mpi, const STRUCT_SUBSET *subset,
    int first_generation, int generation_count){

    /*######################################################################
      Purpose:
        Write one contiguous block of sampling generations before their
        circular-history slots are reused.
      Input parameters:
        input, open sample file and fixed-record layout.
        dream, sample-output controls and circular chain history.
        params, free-parameter mapping and output-selection metadata.
        mpi, MPI island layout.
        subset, coordinates of the current profile.
        first_generation, first sampling-generation index in the block.
        generation_count, number of consecutive generations to write.
      Return:
        0 on success or when sample output is disabled; -1 on invalid state,
        allocation failure, or MPI-I/O failure.
    ######################################################################*/

    if(first_generation < 0 || generation_count < 1
        || first_generation > dream->sampling_generations-generation_count){
      return -1;
    }

    if(dream->sample_output == SAMPLE_OUTPUT_NONE) return 0;
    if(generation_count > INT_MAX/mpi->total_chains) return -1;

    int block_samples = generation_count*mpi->total_chains;
    int selected[MAX_MODEL_PARAMS], noutput = 0;
    for(int param_idx=0; param_idx<params->npar; param_idx++){
      if(SAMPLE_PARAM_SELECTED(dream, params, params->free_index[param_idx])){
        selected[noutput++] = param_idx;
      }
    }
    int row_size = noutput+1;
    /* Bound the temporary buffer to 4 MiB, with complete sample rows. */
    int chunk_samples = (1024*1024)/row_size;
    if(chunk_samples > block_samples) chunk_samples = block_samples;
    float *output = NULL;
    if(mpi->island_rank == 0){
      output = (float *)malloc((size_t)chunk_samples*row_size*sizeof(*output));
    }
    int io_status = mpi->island_rank != 0 || output ? 0 : -1;
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &io_status, 1, MPI_INT,
          MPI_MIN, mpi->island_comm), "synchronize sample buffer allocation");
    }
    if(io_status != 0){
      free(output);
      return -1;
    }

    if(mpi->island_rank == 0){
      double ***chains = TENSOR_DBL(dream->chains);
      double **likelihood = MAT_DBL(dream->likelihood);
      long long block_offset = SAMPLE_RECORD_OFFSET(input, subset)
          +SAMPLE_RECORD_INTS*(long long)sizeof(int)
          +(long long)first_generation*mpi->total_chains*row_size*sizeof(float);
      for(int first=0; first<block_samples; ){
        int count = block_samples-first;
        if(count > chunk_samples) count = chunk_samples;
        int output_idx = 0;
        for(int sample=first; sample<first+count; sample++){
          int slot = (first_generation+sample/mpi->total_chains)
              %dream->history_size;
          int chain_idx = sample%mpi->total_chains;
          for(int param=0; param<noutput; param++){
            output[output_idx++] = (float)chains[slot][chain_idx][selected[param]];
          }
          output[output_idx++] = (float)likelihood[slot][chain_idx];
        }
        long long data_offset = block_offset+(long long)first*row_size 
            *sizeof(float);
        if(MPI_File_write_at(input->sample_file, (MPI_Offset)data_offset,
            output, count*row_size, MPI_FLOAT, MPI_STATUS_IGNORE) != MPI_SUCCESS){
          io_status = -1;
          break;
        }
        first += count;
      }
    }

    free(output);
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(&io_status, 1, MPI_INT, 0,
          mpi->island_comm), "broadcast sample write status");
    }
    return io_status;
}

/*--------------------------------------------------------------------------------*/

int SAMPLE_FILE_CLOSE(STRUCT_INV_IO *input){

    /*######################################################################
      Purpose:
        Close the sample file when it is open.
      Input parameters:
        input, sample-file handle and open-state flag.
      Output parameters:
        input, with the sample file marked closed.
      Return:
        0 on success or when already closed; -1 on close failure.
    ######################################################################*/

    if(!input || !input->sample_file_open) return 0;
    int status = MPI_File_close(&input->sample_file);
    input->sample_file_open = false;

    return status == MPI_SUCCESS ? 0 : -1;

}

/*--------------------------------------------------------------------------------*/

int SAMPLE_ANALY(STRUCT_MPI *mpi, STRUCT_PARA *params, STRUCT_DREAM *dream, 
    STRUCT_INV_IO *input, const STRUCT_SUBSET *subset){
    
    /*######################################################################
      Purpose:
        Summarize the retained DREAM window and commit the sample record.
      Input parameters:
        mpi, MPI island layout and chain distribution.
        params, model parameter metadata.
        dream, retained circular sample history.
        input, result buffers and parallel sample file.
        subset, coordinates of the current profile.
      Return:
        0 on success; -1 for invalid history, allocation, statistics,
        or sample-record write failure.
     ######################################################################*/
    

    int param_idx, generation_idx, chain_idx, index, nsamples;
    bool output_enabled = dream->sample_output != SAMPLE_OUTPUT_NONE;
    if(output_enabled && !input->sample_file_open) return -1;
    int history_count = dream->retained_generations<dream->history_size 
        ? dream->retained_generations : dream->history_size;
    if(history_count < 1 || dream->best_chain < 0
        || dream->best_chain >= mpi->total_chains
        || dream->best_generation < dream->retained_generations-history_count
        || dream->best_generation >= dream->retained_generations) return -1;
        
    int begin_gener = dream->retained_generations-history_count;
    int end_gener = dream->retained_generations-1;
    double ***chains = TENSOR_DBL(dream->chains);
    double **likelihood = MAT_DBL(dream->likelihood);
    int analysis_status = 0;
    double *array = NULL;
    if(history_count > INT_MAX/mpi->total_chains) return -1;
    nsamples = history_count*mpi->total_chains;
    int quantile_idx = (int)(nsamples*0.15865525393145707);

    if(mpi->island_rank == 0){
      array = malloc((size_t)nsamples*sizeof(*array));
      if(!array){ analysis_status = -1; goto analysis_done; }
      double stddev[params->npar], mean[params->npar];
      if(mpi->verbose_level >= 3
          && Chains_STD_Single(mpi->total_chains, begin_gener, end_gener,
              params->npar, chains, dream->history_size, stddev, mean) != 0){
        analysis_status = -1;
        goto analysis_done;
      }
      for(param_idx=0; param_idx<params->nmodel; param_idx++){
        input->result_buffer[param_idx] = params->value_const[param_idx];
        input->error_buffer[param_idx*2] = params->value_const[param_idx];
        input->error_buffer[param_idx*2+1] = params->value_const[param_idx];
      }
      const int best_chain = dream->best_chain;
      const int best_slot = dream->best_generation%dream->history_size;

      for(param_idx=0; param_idx<params->npar ;param_idx++){
        index = 0;
        for(generation_idx=begin_gener; generation_idx<=end_gener; 
            generation_idx++){
          for(chain_idx=0; chain_idx<mpi->total_chains; chain_idx++){
            array[index] = 
                chains[generation_idx%dream->history_size][chain_idx][param_idx];
            index++;
          }
        }

        SORT_VALUES(array, (size_t)nsamples);
        int model_idx = params->free_index[param_idx];
        input->result_buffer[model_idx] = chains[best_slot][best_chain][param_idx];
        input->error_buffer[model_idx*2] = array[quantile_idx];
        input->error_buffer[model_idx*2+1] = array[nsamples-quantile_idx-1];
      }
      input->result_buffer[params->nmodel] =
          likelihood[best_slot][best_chain];

      if(mpi->verbose_level >= 3){
        for(param_idx = 0; param_idx<params->npar; param_idx++){
          char name[64];
          MODEL_PARAMETER_NAME(params, params->free_index[param_idx],
              name, sizeof(name));
          snprintf(message_buffer, sizeof(message_buffer),
              "  %s statistics: best=%e, mean=%e, std=%e, "
              "68.27%% quantiles=[%e, %e]", name,
              input->result_buffer[params->free_index[param_idx]],
              mean[param_idx], stddev[param_idx],
              input->error_buffer[params->free_index[param_idx]*2],
              input->error_buffer[params->free_index[param_idx]*2+1]);
          LOG_WRITE(message_buffer, true, true);
        }
      }
      if(output_enabled){
        int record_header[SAMPLE_RECORD_INTS] = {
            1, dream->sampling_generations*mpi->total_chains, mpi->total_chains};
        if(MPI_File_write_at(input->sample_file,
            (MPI_Offset)SAMPLE_RECORD_OFFSET(input, subset), record_header,
            SAMPLE_RECORD_INTS, MPI_INT, MPI_STATUS_IGNORE) != MPI_SUCCESS)
          analysis_status = -1;
      }
    }

analysis_done:
    free(array);
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(&analysis_status, 1, MPI_INT, 0,
          mpi->island_comm), "broadcast sample analysis status");
    }
    return analysis_status;
}

/*--------------------------------------------------------------------------------*/
