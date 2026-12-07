#include "chain_statistics.h"
#include "numeric_utils.h"
#include <math.h>
#include <stdlib.h>

/*--------------------------------------------------------------------------------*/

static int MPI_SUM_DOUBLE(const STRUCT_MPI *mpi, double local, double *global){

    /*######################################################################
      Purpose:
        Sum one scalar over all ranks in the current DREAM island.
      Input parameters:
        mpi, island communicator and rank count.
        local, contribution from the calling rank.
      Output parameters:
        global, sum available on every participating rank.
      Return:
        0 on success; -1 for null input or an MPI reduction failure.
    ######################################################################*/

    if(!mpi || !global) return -1;
    if(mpi->island_size == 1){
      *global = local;
      return 0;
    }

    return MPI_Allreduce(&local, global, 1, MPI_DOUBLE, MPI_SUM,
        mpi->island_comm) == MPI_SUCCESS ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int MPI_MIN_INT(const STRUCT_MPI *mpi, int local, int *global){

    /*######################################################################
      Purpose:
        Reduce integer status values to the minimum within a DREAM island.
      Input parameters:
        mpi, island communicator and rank count.
        local, status contributed by the calling rank.
      Output parameters:
        global, minimum status available on every participating rank.
      Return:
        0 on success; -1 for null input or an MPI reduction failure.
    ######################################################################*/

    if(!mpi || !global) return -1;
    if(mpi->island_size == 1){
      *global = local;
      return 0;
    }
    
    return MPI_Allreduce(&local, global, 1, MPI_INT, MPI_MIN,
        mpi->island_comm) == MPI_SUCCESS ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

int PSRF(STRUCT_MPI *mpi, double ***chains, int generation,
    const int *param_indices, int nparams, int history_size, double *rhat){

    /*######################################################################
      Purpose:
        Compute the Gelman-Rubin potential scale reduction factor.
      Input parameters:
        mpi, MPI island and local-chain layout.
        chains, circular chain-history buffer.
        generation, current absolute generation index.
        param_indices, selected chain-parameter indices.
        nparams, number of selected parameters.
        history_size, number of retained circular-buffer slots.
      Output parameters:
        rhat, PSRF value for every selected parameter.
      Return:
        0 on success; -1 for invalid input, non-finite samples, allocation
        failure, or an MPI failure.
      Note:
        Brooks and Gelman (1998); Gelman and Rubin (1992).
    ######################################################################*/

    for(int selected=0; selected<nparams; selected++){
      rhat[selected] = INFINITY;
    }

    int begin = generation/2;
    int window_length = generation-begin+1;
    if(window_length > 1500){
      window_length = 1500;
      begin = generation+1-window_length;
    }
    if(window_length > history_size) return -1;

    double *chain_mean = malloc((size_t)mpi->chains_per_rank
        *sizeof(*chain_mean));
    int local_status = chain_mean ? 0 : -1;
    int global_status = 0;
    if(MPI_MIN_INT(mpi, local_status, &global_status) != 0
        || global_status != 0){
      goto failed;
    }

    for(int selected=0; selected<nparams; selected++){
      int param_idx = param_indices[selected];
      double local_mean_sum = 0.0, local_mean_correction = 0.0;

      for(int chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end;
          chain_idx++){
        int local_chain = chain_idx-mpi->chain_begin;
        double sum = 0.0, correction = 0.0;

        for(int gener=begin; gener<=generation; gener++){
          double value = chains[gener%history_size][chain_idx][param_idx];
          SUM_ADD(value, &sum, &correction);
        }

        chain_mean[local_chain] = sum/(double)window_length;
        SUM_ADD(chain_mean[local_chain], &local_mean_sum,
            &local_mean_correction);
      }

      double total_mean_sum = 0.0;

      if(MPI_SUM_DOUBLE(mpi, local_mean_sum, &total_mean_sum) != 0
          || !isfinite(total_mean_sum)){
        goto failed;
      }

      double mean = total_mean_sum/(double)mpi->total_chains;

      double local_between = 0.0, correction = 0.0;

      for(int local_chain=0; local_chain<mpi->chains_per_rank; 
          local_chain++){
        double diff = chain_mean[local_chain]-mean;
        SUM_ADD(diff*diff, &local_between, &correction);
      }

      double local_within = 0.0;
      correction = 0.0;

      for(int chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end;
          chain_idx++){
        int local_chain = chain_idx-mpi->chain_begin;
        for(int gener=begin; gener<=generation; gener++){
          double diff = chains[gener%history_size][chain_idx][param_idx]
              -chain_mean[local_chain];
          SUM_ADD(diff*diff, &local_within, &correction);
        }
      }

      double sums[2] = {local_between, local_within};

      if(mpi->island_size > 1
          && MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM,
              mpi->island_comm) != MPI_SUCCESS) goto failed;

      if(!isfinite(sums[0]) || sums[0] < 0.0
          || !isfinite(sums[1]) || sums[1] < 0.0) goto failed;

      double between = sums[0]/(double)(mpi->total_chains-1);
      double within = sums[1];

      within /= (double)(window_length-1)*(double)mpi->total_chains;
      if(within == 0.0) continue;

      double variance = (double)(window_length-1)/(double)window_length
          *within+between;

      double rhat_squared = ((double)mpi->total_chains+1.0)
          /(double)mpi->total_chains*variance/within
          -(double)(window_length-1)/(double)window_length
          /(double)mpi->total_chains;

      if(!isfinite(rhat_squared) || rhat_squared < 0.0){
        goto failed;
      }
      rhat[selected] = fmax(1.0, sqrt(rhat_squared));
    }

    free(chain_mean);
    return 0;

failed:
    free(chain_mean);
    return -1;
}

/*--------------------------------------------------------------------------------*/

int Chains_STD(STRUCT_MPI *mpi, int begin_generation, int end_generation,
    int nparams, double ***chains, int history_size, double *stddev,
    double *mean){

    /*######################################################################
      Purpose:
        Compute distributed means and sample standard deviations over a
        retained circular-history window.
      Input parameters:
        mpi, MPI island and local-chain layout.
        begin_generation, first absolute generation index, inclusive.
        end_generation, last absolute generation index, inclusive.
        nparams, number of chain parameters.
        chains, circular chain-history buffer.
        history_size, number of retained circular-buffer slots.
      Output parameters:
        stddev, sample standard deviation of every parameter.
        mean, mean value of every parameter.
      Return:
        0 on success; -1 for invalid input, non-finite samples, insufficient
        history, or an MPI failure.
    ######################################################################*/

    int window_length = end_generation-begin_generation+1;
    if(window_length > history_size) return -1;
    double sample_count = (double)window_length*mpi->total_chains;

    for(int param_idx=0; param_idx<nparams; param_idx++){
      double local_sum = 0.0, correction = 0.0;

      for(int gener=begin_generation; gener<=end_generation; gener++){
        int slot = gener%history_size;
        for(int chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end;
            chain_idx++){
          double value = chains[slot][chain_idx][param_idx];
          SUM_ADD(value, &local_sum, &correction);
        }
      }

      double total_sum = 0.0;
      if(MPI_SUM_DOUBLE(mpi, local_sum, &total_sum) != 0
          || !isfinite(total_sum)) return -1;
      mean[param_idx] = total_sum/sample_count;

      double local_squared_sum = 0.0;
      correction = 0.0;

      for(int gener=begin_generation; gener<=end_generation; gener++){
        int slot = gener%history_size;
        for(int chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end;
            chain_idx++){
          double diff = chains[slot][chain_idx][param_idx]-mean[param_idx];
          double squared = diff*diff;
          SUM_ADD(squared, &local_squared_sum, &correction);
        }
      }

      double total_squared_sum = 0.0;
      if(MPI_SUM_DOUBLE(mpi, local_squared_sum, &total_squared_sum) != 0
          || !isfinite(total_squared_sum) || total_squared_sum < 0.0){
        return -1;
      }

      stddev[param_idx] = sqrt(total_squared_sum/(sample_count-1.0));
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

int Chains_STD_Single(int nchains, int begin_generation, int end_generation,
    int nparams, double ***chains, int history_size, double *stddev,
    double *mean){

    /*######################################################################
      Purpose:
        Compute means and sample standard deviations over all chains without
        an MPI reduction.
      Input parameters:
        nchains, total number of chains available in the local buffer.
        begin_generation, first absolute generation index, inclusive.
        end_generation, last absolute generation index, inclusive.
        nparams, number of chain parameters.
        chains, circular chain-history buffer.
        history_size, number of retained circular-buffer slots.
        The caller supplies initialized buffers and a currently retained 
          window.
      Output parameters:
        stddev, sample standard deviation of every parameter.
        mean, mean value of every parameter.
      Return:
        0 on success; -1 for invalid input, non-finite samples, or
        insufficient history.
    ######################################################################*/

    int window_length = end_generation-begin_generation+1;
    if(window_length > history_size) return -1;
    double sample_count = (double)window_length*nchains;

    for(int param_idx=0; param_idx<nparams; param_idx++){
      double sum = 0.0, correction = 0.0;

      for(int gener=begin_generation; gener<=end_generation; gener++){
        int slot = gener%history_size;
        for(int chain_idx=0; chain_idx<nchains; chain_idx++){
          double value = chains[slot][chain_idx][param_idx];
          SUM_ADD(value, &sum, &correction);
        }
      }

      if(!isfinite(sum)) return -1;
      mean[param_idx] = sum/sample_count;

      double squared_sum = 0.0;
      correction = 0.0;

      for(int gener=begin_generation; gener<=end_generation; gener++){
        int slot = gener%history_size;
        for(int chain_idx=0; chain_idx<nchains; chain_idx++){
          double diff = chains[slot][chain_idx][param_idx]-mean[param_idx];
          double squared = diff*diff;
          SUM_ADD(squared, &squared_sum, &correction);
        }
      }

      if(!isfinite(squared_sum) || squared_sum < 0.0) return -1;
      stddev[param_idx] = sqrt(squared_sum/(sample_count-1.0));
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/
