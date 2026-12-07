#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#include "input_reader.h"
#include "logger.h"
#include "timer.h"
#include "me_solver.h"
#include "profile_io.h"
#include "profile_inversion.h"
#include "parallel_runtime.h"
#include "inversion_init.h"
#include "dream.h"
#include "sample_analysis.h"
#include "forward.h"

#define TAG_WORK  1000
#define TAG_COORD 1001
#define TAG_DATA  1002
#define TAG_NOISE 1003
#define TAG_R_WORK  2000
#define TAG_R_COORD 2001
#define TAG_R_DATA  2002
#define TAG_R_ERROR 2003
#define TAG_R_DIAGNOSTICS 2004

#define Input_Path "./input"

/*--------------------------------------------------------------------------------*/

static void REPORT_PROGRESS(const STRUCT_MPI *mpi, const STRUCT_INV_IO *input, 
    int completed_profiles, int *last_reported_row){

    /*######################################################################
      Purpose:
        Report approximate inversion progress in completed image rows.
      Input parameters:
        mpi, MPI rank and logging configuration.
        input, selected inversion geometry and total profile count.
        completed_profiles, number of cached or newly inverted profiles.
      Input/output parameters:
        last_reported_row, most recent row milestone already reported.
    ######################################################################*/

    if(mpi->verbose_level < 1) return;
    int previous_row = *last_reported_row;

    int completed_rows = completed_profiles/input->cache_header.nx;
    if(completed_profiles >= input->counts){
      completed_rows = input->cache_header.ny;
    }

    while(*last_reported_row+5 <= completed_rows){
      *last_reported_row += 5;
      snprintf(message_buffer, sizeof(message_buffer),
          "Inversion progress: y = %d/%d.", *last_reported_row,
          input->cache_header.ny);
      LOG_WRITE(message_buffer, true, true);
    }

    if(completed_rows >= input->cache_header.ny
        && *last_reported_row < input->cache_header.ny){
      *last_reported_row = input->cache_header.ny;
      snprintf(message_buffer, sizeof(message_buffer),
          "Inversion progress: y = %d/%d.", *last_reported_row,
          input->cache_header.ny);
      LOG_WRITE(message_buffer, true, true);
    }
    if(*last_reported_row != previous_row && LOG_FLUSH() != 0)
      LOG_ERROR(ERR_LVL_WARNING, "REPORT_PROGRESS", 
          "Failed to flush progress log.");

}

/*--------------------------------------------------------------------------------*/

static void BROADCAST_MULTIVIEW_PROFILE(STRUCT_MULTIVIEW *multiview,
    const STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Broadcast one co-registered set of profiles within a DREAM island.
      Input parameters:
        mpi, island communicator with its leader at rank zero.
      Input/output parameters:
        multiview, profile buffers supplied by the leader and filled on
          other ranks, including noise buffers in per-pixel noise mode.
    ######################################################################*/

    for(int iview=0; iview<multiview->nviews; iview++){
      STRUCT_STK *stokes = &multiview->stokes[iview];
      MPI_REQUIRE_SUCCESS(MPI_Bcast(stokes->profile, 
          (int)stokes->profile_count,  MPI_DOUBLE, 0, mpi->island_comm), 
          "broadcast Stokes profile");
          
      if(stokes->noise_mode == NOISE_PER_PIXEL){
        MPI_REQUIRE_SUCCESS(MPI_Bcast(stokes->noise, 
            (int)stokes->profile_count,  MPI_DOUBLE, 0, mpi->island_comm), 
            "broadcast profile noise");
      }
    }
}

/*--------------------------------------------------------------------------------*/

static void DISPATCH_PROFILE(STRUCT_MULTIVIEW *multiview,
    STRUCT_SUBSET *subset, int destination){

    /*######################################################################
      Purpose:
        Send one pixel task and advance the dispatcher's input position.
      Input/output parameters:
        multiview, profile buffers filled by reading the current pixel.
        subset, current coordinates, advanced after reading all views.
      Input parameters:
        destination, receiving island leader in MPI_COMM_WORLD.
    ######################################################################*/

    const int work_status = 1;
    MPI_REQUIRE_SUCCESS(MPI_Send(&work_status, 1, MPI_INT, destination,
        TAG_WORK, MPI_COMM_WORLD), "send work status");

    MPI_REQUIRE_SUCCESS(MPI_Send(subset->coord, 2, MPI_INT, destination,
        TAG_COORD, MPI_COMM_WORLD), "send profile coordinates");

    READ_MULTIVIEW_PROFILE(multiview, subset);

    for(int iview=0; iview<multiview->nviews; iview++){
      const STRUCT_STK *stokes = &multiview->stokes[iview];
      MPI_REQUIRE_SUCCESS(MPI_Send(stokes->profile,
          (int)stokes->profile_count, MPI_DOUBLE, destination, TAG_DATA,
          MPI_COMM_WORLD), "send Stokes profile");
      if(stokes->noise_mode == NOISE_PER_PIXEL){
        MPI_REQUIRE_SUCCESS(MPI_Send(stokes->noise,
            (int)stokes->profile_count, MPI_DOUBLE, destination, TAG_NOISE,
            MPI_COMM_WORLD), "send profile noise");
      }
    }
}

/*--------------------------------------------------------------------------------*/

int main(int argc, char *argv[]) {

    /*######################################################################
      Purpose:
        Run MultiViewINV with MPI island parallelism.
      Input parameters:
        argc, number of command-line arguments.
        argv, command-line arguments; argv[1] optionally selects the input 
          file.
      Return:
        0 on success; 1 for initialization failure; 2 when one or more
        profiles fail during inversion.
     ######################################################################*/
  
    /*---------- Initialize the MPI Execution Environment ----------*/

    if(MPI_Init(&argc, &argv) != MPI_SUCCESS) return EXIT_FAILURE;
    MPI_Status status;

    setbuf(stderr, NULL);

    STRUCT_MPI mpi = {0};
    if(MPI_SETUP(&mpi) != 0){
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      return EXIT_FAILURE;
    }
    LOG_SET_CONSOLE(mpi.world_rank == 0);

    STRUCT_TIMER timer = {0};
    TIMER_START(&timer);

    const char *filename = (argc>=2) ? argv[1] : Input_Path;

    STRUCT_MULTIVIEW multiview = {0};
    STRUCT_INV_IO *input = &multiview.inversion_io;
    STRUCT_PARA *params = &multiview.joint_params;
    STRUCT_SUBSET subset = {0};
    STRUCT_SUBSET result_subset = {0};
    STRUCT_DREAM dream = {0};
    int exit_code = 0;
    int close_status = 0, cleanup_failed = 0;
    bool islands_initialized = false;

    int init_status = RDINPUT_MULTIVIEW(filename, &multiview, &dream, &mpi);

    if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status) != 0) init_status = -1;

    if(init_status != 0){
      exit_code = 1;
      goto cleanup;
    }

    if(input->run_mode == RUN_FORWARD && mpi.world_size != 1){
      LOG_ERROR(ERR_LVL_ERROR, "main", 
          "FORWARD mode requires one MPI process.\n");
    }

    if(input->run_mode == RUN_INVERT){
      init_status = MPI_Init_Islands(&mpi, dream.nchains);
      islands_initialized = true;
      if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status)!=0) init_status=-1;
      if(init_status != 0){
        exit_code = 1;
        goto cleanup;
      }

      if(mpi.verbose_level >= 2 && mpi.verbose_level < 4
          && mpi.island_rank == 0 && mpi.world_rank != 0){
        char island_log[Max_Line_Length+32];
        snprintf(island_log, sizeof(island_log), "%s_island_%03d",
            input->log_path, mpi.island_id);
        if(LOG_INIT(island_log) != 0){
          LOG_ERROR(ERR_LVL_ERROR, "main", 
              "Cannot open the island log file.");
        }
      }
    }

    init_status = READ_MULTIVIEW_WAVELENGTH(&multiview, &mpi);
    if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status)!=0) init_status=-1;
    if(init_status != 0){
      exit_code = 1;
      goto cleanup;
    }

    init_status = INIT_INV_MULTIVIEW(&multiview, &dream, &mpi, &subset);
    if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status)!=0) init_status=-1;
    if(init_status != 0){
      exit_code = 1;
      goto cleanup;
    }

    if(input->run_mode == RUN_FORWARD){
      if(FORWARD_RUN(&multiview) != 0) exit_code = 1;
      goto cleanup;
    }

    int stop_signal = -1, work_status = 1, cache_idx = 0;
    const int result_count = params->nmodel+1;
    const int error_count = params->nmodel*2;
    int local_failed_profiles = 0;
    int completed_profiles = 0, source_rank, has_work = 0;
    int last_reported_row = 0;

    init_status = CACHE_INIT(input, &mpi, params, &multiview);
    if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status)!=0) init_status=-1;
    if(init_status == 0){
      init_status = SAMPLE_FILE_INIT(input, params, &dream, &mpi);
      if(MPI_SYNC_STATUS(MPI_COMM_WORLD, &init_status)!=0) init_status=-1;
    }
    if(init_status != 0){
      exit_code = 1;
      goto cleanup;
    }

    TIMER_REPORT(&timer, &mpi, "Initialization completed");
    if(mpi.world_rank == 0) LOG_WRITE("Inversion started.", 
        true, mpi.verbose_level>=1); 

    subset.processed = 0;
    if(mpi.nislands == 1){

      while(1){
        if(mpi.island_rank == 0){
          while(subset.processed<input->counts 
              && input->cache[cache_idx]){
            PIXEL_ADVANCE(input, &subset);
            cache_idx++;
            completed_profiles++;
            REPORT_PROGRESS(&mpi, input, completed_profiles,
                &last_reported_row);
          }

          if(subset.processed>=input->counts){
            work_status = stop_signal;
          }else{
            result_subset.coord[0] = subset.coord[0];
            result_subset.coord[1] = subset.coord[1];
            READ_MULTIVIEW_PROFILE(&multiview, &subset);
            work_status = 1;
            cache_idx++;
          }
        }

        if(mpi.island_size > 1){
          MPI_REQUIRE_SUCCESS(MPI_Bcast(&work_status, 1, MPI_INT, 0,
              mpi.island_comm), "broadcast work status");
        }
        if(work_status < 0) break;

        if(mpi.island_size > 1){
          MPI_REQUIRE_SUCCESS(MPI_Bcast(result_subset.coord, 2, MPI_INT, 0,
              mpi.island_comm), "broadcast profile coordinates");
          BROADCAST_MULTIVIEW_PROFILE(&multiview, &mpi);
        }

        int profile_status = INVERT_PROFILE(&mpi, &multiview,
            &dream, &result_subset);

        if(mpi.island_rank == 0){
          WRITE_RESULT(input, &result_subset, profile_status >= 0);
          if(profile_status < 0) local_failed_profiles++;
          completed_profiles++;
          REPORT_PROGRESS(&mpi, input, completed_profiles,
              &last_reported_row);
        }
      }
    }

    else if(mpi.is_master){

      int workers_per_island = (mpi.world_size-1)/mpi.nislands;
      int extra_workers = (mpi.world_size-1)%mpi.nislands;
      int island_id = 0;

      for(cache_idx=0; island_id<mpi.nislands 
          && subset.processed<input->counts; cache_idx++){

        if(input->cache[cache_idx]){
          PIXEL_ADVANCE(input, &subset);
          completed_profiles++;
          REPORT_PROGRESS(&mpi, input, completed_profiles,
              &last_reported_row);
        }else{
          int leader = 1+island_id*workers_per_island 
              +(island_id<extra_workers ? island_id : extra_workers);

          DISPATCH_PROFILE(&multiview, &subset, leader);
          island_id++;
        }
      }

      for(; island_id<mpi.nislands; island_id++){
        int leader = (1+island_id*workers_per_island 
            +(island_id<extra_workers ? island_id : extra_workers));
        MPI_REQUIRE_SUCCESS(MPI_Send(&stop_signal, 1, MPI_INT, leader, 
            TAG_WORK, MPI_COMM_WORLD), "send stop signal");
      }

      while(completed_profiles<input->counts){
        int profile_status = 0;
        MPI_RECV_EXACT(&profile_status, 1, MPI_INT, MPI_ANY_SOURCE,
            TAG_R_WORK, MPI_COMM_WORLD, &status);

        source_rank = status.MPI_SOURCE;
        if(!MPI_IS_ISLAND_LEADER(&mpi, source_rank)){
          LOG_ERROR(ERR_LVL_ERROR, "main",
              "received a result from a non-leader MPI rank.\n");
        }
        MPI_RECV_EXACT(result_subset.coord, 2, MPI_INT, source_rank,
            TAG_R_COORD, MPI_COMM_WORLD, &status);

        MPI_RECV_EXACT(input->result_buffer, result_count, MPI_DOUBLE, 
            source_rank, TAG_R_DATA, MPI_COMM_WORLD, &status);

        MPI_RECV_EXACT(input->error_buffer, error_count, MPI_DOUBLE,
            source_rank, TAG_R_ERROR, MPI_COMM_WORLD, &status);
        MPI_RECV_EXACT(input->diagnostics_buffer, 3, MPI_DOUBLE,
            source_rank, TAG_R_DIAGNOSTICS, MPI_COMM_WORLD, &status);

        WRITE_RESULT(input, &result_subset, profile_status >= 0);
        if(profile_status < 0) local_failed_profiles++;

        completed_profiles++;
        REPORT_PROGRESS(&mpi, input, completed_profiles,
            &last_reported_row);
        has_work = 0;
        while(subset.processed < input->counts){
          if(input->cache[cache_idx]){
            cache_idx++;
            PIXEL_ADVANCE(input, &subset);
            completed_profiles++;
            REPORT_PROGRESS(&mpi, input, completed_profiles,
                &last_reported_row);
          }else{
            has_work = 1;
            break;
          }
        }

        if(has_work){
          cache_idx++;
          DISPATCH_PROFILE(&multiview, &subset, source_rank);
        }else{
          MPI_REQUIRE_SUCCESS(MPI_Send(&stop_signal, 1, MPI_INT, source_rank,
              TAG_WORK, MPI_COMM_WORLD), "send stop signal");
        }
      }
  
    }else{
      while(1){
        if(mpi.island_rank == 0){
          MPI_RECV_EXACT(&work_status, 1, MPI_INT, 0, TAG_WORK,
              MPI_COMM_WORLD, &status);
        }
        MPI_REQUIRE_SUCCESS(MPI_Bcast(&work_status, 1, MPI_INT, 0,
            mpi.island_comm), "broadcast work status");
        if(work_status < 0) break;

        if(mpi.island_rank == 0){
          MPI_RECV_EXACT(subset.coord, 2, MPI_INT, 0, TAG_COORD,
              MPI_COMM_WORLD, &status);
          for(int iview=0; iview<multiview.nviews; iview++){
            STRUCT_STK *stokes = &multiview.stokes[iview];
            MPI_RECV_EXACT(stokes->profile, (int)stokes->profile_count,
                MPI_DOUBLE, 0, TAG_DATA, MPI_COMM_WORLD, &status);
            if(stokes->noise_mode == NOISE_PER_PIXEL){
              MPI_RECV_EXACT(stokes->noise, (int)stokes->profile_count,
                  MPI_DOUBLE, 0, TAG_NOISE, MPI_COMM_WORLD, &status);
            }
          }
        }
        MPI_REQUIRE_SUCCESS(MPI_Bcast(subset.coord, 2, MPI_INT, 0,
            mpi.island_comm), "broadcast profile coordinates");
        BROADCAST_MULTIVIEW_PROFILE(&multiview, &mpi);

        int profile_status = INVERT_PROFILE(&mpi, &multiview,
            &dream, &subset);
        if(mpi.island_rank == 0){
          MPI_REQUIRE_SUCCESS(MPI_Send(&profile_status, 1, MPI_INT, 0, 
              TAG_R_WORK, MPI_COMM_WORLD), "send profile status");
          MPI_REQUIRE_SUCCESS(MPI_Send(subset.coord, 2, MPI_INT, 0, 
              TAG_R_COORD, MPI_COMM_WORLD), "send result coordinates");
          MPI_REQUIRE_SUCCESS(MPI_Send(input->result_buffer, result_count, 
              MPI_DOUBLE, 0, TAG_R_DATA, MPI_COMM_WORLD), 
              "send inversion result");
          MPI_REQUIRE_SUCCESS(MPI_Send(input->error_buffer, error_count, 
              MPI_DOUBLE, 0, TAG_R_ERROR, MPI_COMM_WORLD), 
              "send parameter quantiles");
          MPI_REQUIRE_SUCCESS(MPI_Send(input->diagnostics_buffer, 3,
              MPI_DOUBLE, 0, TAG_R_DIAGNOSTICS, MPI_COMM_WORLD),
              "send sampling diagnostics");
        }
      }
    }
    
    int total_failed_profiles = 0;
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(&local_failed_profiles, 
        &total_failed_profiles, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD),
        "reduce failed-profile count");
    if(total_failed_profiles > 0){
      exit_code = 2;
      if(mpi.world_rank == 0){
        char message[128];
        snprintf(message, sizeof(message),
            "%d profile inversion(s) failed; zero results were written "
            "without marking them complete in the cache.\n",
            total_failed_profiles);
        LOG_ERROR(ERR_LVL_WARNING, "main", message);
      }
    }

cleanup:
    close_status = SAMPLE_FILE_CLOSE(input);
    MPI_REQUIRE_SUCCESS(MPI_SYNC_STATUS(MPI_COMM_WORLD, &close_status),
        "synchronize sample-file close status");
    cleanup_failed = close_status != 0;
    if(cleanup_failed && mpi.world_rank == 0){
      LOG_ERROR(ERR_LVL_WARNING, "main", 
          "failed to close the sample file.\n");
    }
    FREE_MULTIVIEW_CONFIG(&multiview);

    FREE_TENSOR(dream.chains);
    FREE_MATRIX(dream.likelihood);
    Free_Dream(&dream);

    TIMER_REPORT(&timer, &mpi, "Execution time");
    if(CLOSE_FILES() != 0) cleanup_failed = 1;

#ifdef USE_GSL
    if(mpi.rank_rng && mpi.rank_rng->gsl) gsl_rng_free(mpi.rank_rng->gsl);
#endif
    free(mpi.rank_rng);

    if(islands_initialized && mpi.island_comm != MPI_COMM_NULL 
        && mpi.island_comm != MPI_COMM_WORLD){
      if(MPI_Comm_free(&mpi.island_comm)!=MPI_SUCCESS) cleanup_failed=1;
    }
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &cleanup_failed, 1,
        MPI_INT, MPI_MAX, MPI_COMM_WORLD), "reduce cleanup failures");
    if(cleanup_failed) exit_code = 1;
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &exit_code, 1,
        MPI_INT, MPI_MAX, MPI_COMM_WORLD), "synchronize exit status");
    if(MPI_Finalize() != MPI_SUCCESS) exit_code = 1;

    return exit_code;
}

/*--------------------------------------------------------------------------------*/
