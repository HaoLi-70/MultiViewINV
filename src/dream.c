
#include "dream.h"
#include "chain_statistics.h"
#include "likelihood.h"
#include "logger.h"
#include "profile_io.h"
#include "random.h"
#include "sample_analysis.h"
#include "sorting.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

#define DREAM_VERBOSE(mpi, level, fmt, ...)                                   \
    do{                                                                       \
      if((mpi)->island_rank == 0 && (mpi)->verbose_level >= (level)){         \
        snprintf(message_buffer, sizeof(message_buffer), fmt, ##__VA_ARGS__); \
        LOG_WRITE(message_buffer, true, true);                                \
      }                                                                       \
    }while(0)

#define rhat_limit 1.2

/*--------------------------------------------------------------------------------*/

static int DREAM_Allgather(double **chains, double *likelihood, STRUCT_MPI *mpi, 
    int nparams){

    /*######################################################################
      Purpose:
        Gather the current chain states and log-likelihoods within an island.
      Input parameters:
        chains, current parameter values for all chains.
        likelihood, current log-likelihood values for all chains.
        mpi, MPI island layout and local chain distribution.
        nparams, number of parameters in each chain.
      Output parameters:
        chains, populated with the states from every island rank.
        likelihood, populated with the values from every island rank.
      Return:
        0 on success.
     ######################################################################*/

    if(mpi->chains_per_rank > INT_MAX/nparams) return -1;

    MPI_REQUIRE_SUCCESS(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
        chains[0], mpi->chains_per_rank*nparams, MPI_DOUBLE,
        mpi->island_comm), "gather chain states");

    MPI_REQUIRE_SUCCESS(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
        likelihood, mpi->chains_per_rank, MPI_DOUBLE, mpi->island_comm),
        "gather chain likelihoods");

    return 0;
}

/*--------------------------------------------------------------------------------*/

static int Bounds_Enforce(double *sample, STRUCT_PARA *params, 
    bool observer_frame){
    
    /*######################################################################
      Purpose:
        Map sampled parameters back into their configured bounds.
      Input parameters:
        sample, proposed model parameters.
        params, parameter bounds and parameter count.
        observer_frame, enable ambiguity handling only in a single-view frame.
      Output parameters:
        sample, bounded model parameters.
      Return:
        0 on success.
     ######################################################################*/
    
    int param_idx;

    const int bx_idx = params->bx_free_index;
    const int by_idx = params->by_free_index;

    /* Transverse reversal is equivalent only in the single observer frame */
    if(observer_frame && bx_idx >= 0 && by_idx >= 0
        && fabs(params->bounds[by_idx][0]) <= 1e-12
        && params->bounds[by_idx][1] > 0.0
        && sample[by_idx] < 0.0){
      sample[by_idx] = -sample[by_idx];
      sample[bx_idx] = -sample[bx_idx];
    }

    for(param_idx=0; param_idx<params->npar; param_idx++){
      const double lower = params->bounds[param_idx][0];
      const double upper = params->bounds[param_idx][1];
      const double width = upper-lower;

      if(!isfinite(sample[param_idx])) return -1;

      if(width == 0.0){
        sample[param_idx] = lower;
      }else if(sample[param_idx] < lower || sample[param_idx] > upper){
        const double period = 2.0*width;
        double offset = fmod(sample[param_idx]-lower, period);
        if(offset < 0.0) offset += period;
        if(offset > width) offset = period-offset;
        sample[param_idx] = lower+offset;
      }
    }
    
    return 0;   
}

/*--------------------------------------------------------------------------------*/

static int Rm_Outlierchain(STRUCT_MPI *mpi, STRUCT_DREAM *dream, 
    int generation){

    /*######################################################################
      Purpose:
        Remove the outlier chains.
      Input parameters:
        mpi, MPI island layout and local chain range.
        dream, circular sample and likelihood history.
        nparams, number of model parameters.
        generation, current generation index.
      Output parameters:
        dream, with detected outliers replaced by the best chain.
      Return:
        the number of outlier chains.
      Note:
        Vrugt, j. A., et al. 2009. International Journal of Nonlinear 
        Science & Numerical Simulation, 10(3), 273-290
     ######################################################################*/
    
    double ***chains = TENSOR_DBL(dream->chains);
    double **likelihood = MAT_DBL(dream->likelihood);
    int nparams = dream->nparams;

    int Begin = generation/2;
    int window_limit = dream->history_size < 1500
        ? dream->history_size : 1500;

    if(generation-Begin+1 > window_limit){
      Begin = generation+1-window_limit;
    }
    int window_length = generation-Begin+1;
    double *mean_likelihood = calloc(mpi->total_chains,
        sizeof(*mean_likelihood));
    int *indices = malloc((size_t)mpi->total_chains*sizeof(*indices));
    int allocation_status = mean_likelihood && indices ? 0 : -1;
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &allocation_status,
          1, MPI_INT, MPI_MIN, mpi->island_comm),
          "synchronize outlier workspace allocation");
    }
    if(allocation_status != 0){
      free(mean_likelihood);
      free(indices);
      return -1;
    }

    int chain_idx, generation_idx, param_idx;

    for(chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end; chain_idx++){
	    mean_likelihood[chain_idx] = 0;
      for(generation_idx=Begin; generation_idx<=generation; generation_idx++){
        mean_likelihood[chain_idx] += 
            likelihood[generation_idx%dream->history_size][chain_idx];
      }
      mean_likelihood[chain_idx] /= window_length;
    }

    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
          mean_likelihood, mpi->chains_per_rank, MPI_DOUBLE,
          mpi->island_comm), "gather mean likelihoods");
    }

    int sort_status = 0;
    if(mpi->island_rank == 0){
      sort_status = SORT_INDICES(mean_likelihood, 
          (size_t)mpi->total_chains, indices);
    }

    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(&sort_status, 1, MPI_INT, 0,
          mpi->island_comm), "broadcast outlier sorting status");
    }

    if(sort_status != 0){
      free(mean_likelihood);
      free(indices);
      return -1;
    }
    
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(indices, mpi->total_chains, MPI_INT, 0,
          mpi->island_comm), "broadcast sorted chain indices");
    }
    
    double Qr = mean_likelihood[indices[mpi->total_chains*3/4]] 
        -mean_likelihood[indices[mpi->total_chains/4]];
    double Omega = mean_likelihood[indices[mpi->total_chains/4]]-Qr*2;
    
    int noutliers=0;

    for(chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end; chain_idx++){
      if(mean_likelihood[chain_idx]<Omega){
        noutliers++;
               
        for(param_idx=0; param_idx<nparams; param_idx++){
          int slot = generation%dream->history_size;
          chains[slot][chain_idx][param_idx] = 
              chains[slot][indices[mpi->total_chains-1]][param_idx];
        }
        int slot = generation%dream->history_size;
        likelihood[slot][chain_idx] =
            likelihood[slot][indices[mpi->total_chains-1]];
      }        
    }

    if(mpi->island_size > 1){
      int gener_slot = generation%dream->history_size;
      if(DREAM_Allgather(chains[gener_slot], likelihood[gener_slot], mpi,
          nparams) != 0){
        free(mean_likelihood);
        free(indices);
        return -1;
      }
    }

    int total_outliers = noutliers;
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Allreduce(&noutliers, &total_outliers, 1,
          MPI_INT, MPI_SUM, mpi->island_comm), "reduce outlier count");
    }

    if(total_outliers > 0){
      DREAM_VERBOSE(mpi, 3, "Generation %d: replaced %d outlier chains.", 
          generation, total_outliers);
    }
 
    free(mean_likelihood);
    free(indices);
    return total_outliers;
}

/*--------------------------------------------------------------------------------*/

static int Init_Cr(STRUCT_DREAM *dream){
    
    /*######################################################################
      Purpose:
        Reset crossover statistics and reuse proposal work arrays per pixel.
      Input parameters:
        dream, DREAM state with ncr already configured.
        dream->nparams, number of model parameters.
      Output parameters:
        dream, with reset statistics and reused or resized work arrays.
      Return:
        0 on success.
     ######################################################################*/
    
    if(!dream || dream->ncr < 1 || dream->nparams < 1) return -1;

    if(dream->work_ncr != dream->ncr
        || dream->work_nparams != dream->nparams) Free_Dream(dream);

    if(!dream->crossover){
      dream->crossover = (double *)calloc((size_t)dream->ncr+1, sizeof(double));
      dream->probabilities = (double *)calloc((size_t)dream->ncr+1,
          sizeof(double));
      dream->delta = (double *)calloc((size_t)dream->ncr+1, sizeof(double));
      dream->delta_sum = (double *)calloc((size_t)dream->ncr+1, sizeof(double));
      dream->delta_total = (double *)calloc((size_t)dream->ncr+1,
          sizeof(double));
      dream->counts = (int *)calloc((size_t)dream->ncr+1, sizeof(int));
      dream->counts_sum = (int *)calloc((size_t)dream->ncr+1, sizeof(int));
      dream->counts_total = (int *)calloc((size_t)dream->ncr+1, sizeof(int));

      if(!dream->crossover || !dream->probabilities || !dream->delta 
          || !dream->delta_sum || !dream->delta_total || !dream->counts 
          || !dream->counts_sum || !dream->counts_total){
        Free_Dream(dream);
        return -1;
      }
    }

    int i;

    for(i=1; i<=dream->ncr; i++){
      dream->crossover[i] = ((double)(i))/dream->ncr;
      dream->delta[i] = dream->delta_sum[i] = 0;
      dream->counts_sum[i] = 0;
      dream->delta_total[i] = 1;
      dream->probabilities[i] = 1.0/dream->ncr;
      dream->counts[i] = 0;
      dream->counts_total[i] = 1;
    }

    if(!dream->jump_dims){
      dream->jump_dims = (int *)malloc(sizeof(int)*(size_t)dream->nparams);
      dream->diff = (double *)malloc(sizeof(double)*(size_t)dream->nparams);
      dream->scale_noise = (double *)malloc(
          sizeof(double)*(size_t)dream->nparams);
      dream->additive_noise = (double *)malloc(
          sizeof(double)*(size_t)dream->nparams);

      if(!dream->jump_dims || !dream->diff || !dream->scale_noise 
          || !dream->additive_noise){
        Free_Dream(dream);
        return -1;
      }
    }

    dream->work_ncr = dream->ncr;
    dream->work_nparams = dream->nparams;
    return 0 ;
}

/*--------------------------------------------------------------------------------*/

static void Cr_distance(STRUCT_DREAM *dream, int chain_idx, 
    int generation_idx, int cr_idx, const double *stddev){
    
    /*######################################################################
      Purpose:
        Compute the squared normalized jumping distance.
      Input parameters:
        chain_idx, the index of current chain.
        generation_idx, the index of current generation.
        cr_idx, the index of CR value chosen.
        stddev, previous-generation standard deviations cached once per rank.
        dream, circular chain history, parameter count, and crossover state.
      Output parameters:
        dream, with the selected crossover accumulator and count updated.
     ######################################################################*/
    
    int param_idx;
    int nparams = dream->nparams;
    int history_size = dream->history_size;
    double ***chains = TENSOR_DBL(dream->chains);

    int curr_slot = generation_idx%history_size;
    int prev_slot = (generation_idx-1)%history_size;
    
    double distance = 0.0;
    for(param_idx=0; param_idx<nparams; param_idx++){
      if(stddev[param_idx] > 0.0){
        double jump = (chains[curr_slot][chain_idx][param_idx]
            -chains[prev_slot][chain_idx][param_idx])/stddev[param_idx];
        distance += jump*jump;
      }
    }

    double updated = dream->delta[cr_idx]+distance;

    if(!isfinite(updated)) return;

    dream->delta[cr_idx] = updated;
    dream->counts[cr_idx]++;
}

/*--------------------------------------------------------------------------------*/

static int Cr_Prob(STRUCT_DREAM *dream, STRUCT_MPI *mpi){
    
    /*######################################################################
      Purpose:
        Update the sampling probability of each crossover value.
      Input parameters:
        dream, crossover statistics accumulated by the local rank.
        mpi, MPI island communicator and rank information.
      Output parameters:
        dream, synchronized crossover totals and updated probabilities.
      Return:
        0 on success.
     ######################################################################*/
    
    int i;
    double total_score=0.0;

    MPI_REQUIRE_SUCCESS(MPI_Allreduce(dream->delta+1, dream->delta_sum+1,
        dream->ncr, MPI_DOUBLE, MPI_SUM, mpi->island_comm),
        "reduce crossover distances");
    MPI_REQUIRE_SUCCESS(MPI_Allreduce(dream->counts+1, dream->counts_sum+1,
        dream->ncr, MPI_INT, MPI_SUM, mpi->island_comm),
        "reduce crossover counts");

    if(mpi->island_rank == 0){
      for(i=1; i<=dream->ncr; i++){
        dream->delta_total[i] += dream->delta_sum[i];
        dream->counts_total[i] += dream->counts_sum[i];
        if(!isfinite(dream->delta_total[i])){
          dream->delta_total[i] = 1.0;
          dream->counts_total[i] = 1;
        }
        if(dream->counts_total[i] > 0){
          dream->probabilities[i] = dream->delta_total[i] 
              /dream->counts_total[i];
          total_score += dream->probabilities[i];
        }else{
          dream->probabilities[i] = 0.0;
        }
      }

      if(isfinite(total_score) && total_score > 0.0){
        for(i=1; i<=dream->ncr; i++){
          dream->probabilities[i] /= total_score;
        }
      }else{
        for(i=1; i<=dream->ncr; i++){
          dream->probabilities[i] = 1.0/dream->ncr;
        }
      }
    }

    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(dream->counts_total+1, dream->ncr,
          MPI_INT, 0, mpi->island_comm), "broadcast crossover counts");
      MPI_REQUIRE_SUCCESS(MPI_Bcast(dream->delta_total+1, dream->ncr,
          MPI_DOUBLE, 0, mpi->island_comm), "broadcast crossover distances");
      MPI_REQUIRE_SUCCESS(MPI_Bcast(dream->probabilities+1, dream->ncr,
          MPI_DOUBLE, 0, mpi->island_comm), "broadcast crossover probabilities");
    }

    for(i=1; i<=dream->ncr; i++){
      dream->delta[i] = 0;
      dream->counts[i] = 0;
    }
   
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int Sample_Cr(STRUCT_DREAM *dream, STRUCT_MPI *mpi){
    
    /*######################################################################
      Purpose:
        Sample a crossover index from the current categorical distribution.
      Input parameters:
        dream, crossover probabilities.
        mpi, random-number-generator state for the current rank.
      Return:
        Selected crossover index in the range 1 through ncr.
     ######################################################################*/
    
    int i;
    double tmp = RNG_UNIFORM(mpi->rank_rng);
    
    for(i=1; i<=dream->ncr; i++){
      tmp -= dream->probabilities[i];
      if(tmp<0) return i;
    }
    
    return dream->ncr; 
}

/*--------------------------------------------------------------------------------*/

static int Sample_PairNum(int max_pairs, STRUCT_MPI *mpi){
    
    /*######################################################################
      Purpose:
        Sample the number of chain pairs used to generate a jump.
      Input parameters:
        max_pairs, maximum permitted number of chain pairs.
        mpi, random-number-generator state for the current rank.
      Return:
        Number of chain pairs, uniformly sampled from 1 through max_pairs.
     ######################################################################*/
    
    /*
    int i, npairs=1;
    double tmp = RNG_UNIFORM(mpi->rank_rng);
    
    for(i=1; i<=max_pairs; i++){
      if(tmp<1.0/max_pairs){
        npairs=i;
        break;
      }else{
        tmp-=1.0/max_pairs;
      }
    }
    
    return npairs; 
    */

    return 1+(int)(RNG_UNIFORM(mpi->rank_rng)*max_pairs);
}

/*--------------------------------------------------------------------------------*/

static int Chain_Init_Dream(STRUCT_MPI *mpi, STRUCT_DREAM *dream, 
    STRUCT_PARA *params, STRUCT_MULTIVIEW *multiview){
    
    /*######################################################################
      Purpose:
        Initialize DREAM chain states and their log-likelihoods.
      Input parameters:
        mpi, MPI island layout and local chain range.
        params, model parameter bounds and initialization controls.
        multiview, all observed Stokes profiles used by the likelihood.
      Output parameters:
        dream, reused or resized history buffers containing initial states.
      Return:
        0 on success.
     ######################################################################*/

    int param_idx, chain_idx;

    int max_generations = dream->burnin_generations+1
        > dream->sampling_generations ? dream->burnin_generations+1
        : dream->sampling_generations;

    dream->history_size = max_generations < DREAM_HISTORY_MAX
        ? max_generations : DREAM_HISTORY_MAX;

    if(dream->history_size < 2) dream->history_size = 2;

    if(!dream->chains.data_ptr || !dream->likelihood.data_ptr
        || dream->chains.ni != dream->history_size
        || dream->chains.nj != mpi->total_chains
        || dream->chains.nk != params->npar
        || dream->likelihood.ni != dream->history_size
        || dream->likelihood.nj != mpi->total_chains){
      FREE_TENSOR(dream->chains);
      FREE_MATRIX(dream->likelihood);
      dream->chains = TENSOR(0, dream->history_size-1, 0,
          mpi->total_chains-1, 0, params->npar-1, enum_dbl, false);
      dream->likelihood = MATRIX(0, dream->history_size-1, 0,
          mpi->total_chains-1, enum_dbl, false);
    }

    if(!dream->chains.data_ptr || !dream->likelihood.data_ptr){
      FREE_TENSOR(dream->chains);
      FREE_MATRIX(dream->likelihood);
      return -1;
    }

    double ***chains = TENSOR_DBL(dream->chains);
    double **likelihood = MAT_DBL(dream->likelihood);

    for(chain_idx = mpi->chain_begin; chain_idx <= mpi->chain_end; 
        chain_idx++){
      for(param_idx = 0; param_idx < params->npar; param_idx++){
        int model_index = params->free_index[param_idx];
        int view_index = params->model_view[model_index];
        const STRUCT_PARA *view_params = view_index >= 0
            ? &multiview->view_params[view_index] : NULL;
            
        if(params->kind[model_index] == PARAM_VLOS && view_params
            && view_params->initial_vlos_valid){
          double lower = view_params->initial_vlos_bounds[0];
          double width = view_params->initial_vlos_bounds[1]-lower;
          chains[0][chain_idx][param_idx] = lower
              +width*RNG_UNIFORM(mpi->rank_rng);
        }else if(params->narrower_guess[param_idx]){
          chains[0][chain_idx][param_idx] = 
              (RNG_UNIFORM(mpi->rank_rng)-0.5) 
              *(params->bounds[param_idx][1] 
              -params->bounds[param_idx][0])*0.3 
              +0.5*(params->bounds[param_idx][0] 
              +params->bounds[param_idx][1]);
        }else{
           chains[0][chain_idx][param_idx] = 
              RNG_UNIFORM(mpi->rank_rng) 
              *(params->bounds[param_idx][1] 
              -params->bounds[param_idx][0]) 
              +params->bounds[param_idx][0];
        }
      }
      likelihood[0][chain_idx] = Likelihood_Log_Joint(chains[0][chain_idx],
          multiview);
      if(!isfinite(likelihood[0][chain_idx])) return -2;
    }

    return 0;    
}

/*--------------------------------------------------------------------------------*/

static int Dream_Dim(STRUCT_MPI *mpi, STRUCT_DREAM *dream, int cr_idx){
    
    /*######################################################################
      Purpose:
        Select the parameter dimensions included in a DREAM jump.
      Input parameters:
        mpi, MPI state and random-number-generator states.
        dream, DREAM crossover values.
        params, model parameter metadata.
        cr_idx, index of the selected crossover value.
      Output parameters:
        jump_dims, indices of the selected parameter dimensions.
      Return:
        Number of selected dimensions.
     ######################################################################*/

    int i=0, njump=0;
    
    for(i=0; i<dream->nparams; i++){
      dream->jump_dims[i] = -1;
    }
    
    for(i=0; i<dream->nparams; i++){
      if(RNG_UNIFORM(mpi->rank_rng)<=dream->crossover[cr_idx]){
        dream->jump_dims[njump] = i;
        njump++;
      }  
    }
    
    if(njump==0){
      dream->jump_dims[0]=(int)(RNG_UNIFORM(mpi->rank_rng)*dream->nparams);
      njump = 1;
    }
    
    return njump;
}

/*--------------------------------------------------------------------------------*/

static void Dream_Diff(STRUCT_MPI *mpi, double **chains, int chain_idx, 
    int npairs, int njump, int *jump_dims, double *diff){
    
    /*######################################################################
      Purpose:
        Calculate differential-evolution jumps from random chain pairs.
      Input parameters:
        mpi, MPI state and random-number-generator states.
        chains, current states of all chains.
        chain_idx, index of the current chain, which cannot be selected.
        npairs, number of random chain pairs.
        njump, number of dimensions in the jump.
        jump_dims, indices of the dimensions in the jump.
      Output parameters:
        diff, summed pair differences for the selected dimensions.
     ######################################################################*/
        
    int Pairs[2*npairs];
    int i, j;

    for(i=0; i<2*npairs; i++){
      int candidate;
      bool duplicate;

      do{
        candidate = (int)(RNG_UNIFORM(mpi->rank_rng) 
            *mpi->total_chains);
        duplicate = candidate == chain_idx;
        for(j=0; j<i && !duplicate; j++){
          duplicate = candidate == Pairs[j];
        }
      }while(duplicate);
      Pairs[i] = candidate;
    }

    for(i=0; i<njump; i++){   
      diff[i] = 0;
      for(j=0; j<npairs; j++){
        diff[i] += chains[Pairs[j*2]][jump_dims[i]] 
            -chains[Pairs[j*2+1]][jump_dims[i]];
      }     
    }
}

/*--------------------------------------------------------------------------------*/

static int Dream_Sample(STRUCT_MPI *mpi, STRUCT_DREAM *dream, 
    STRUCT_PARA *params, int npairs, double **chains, int chain_idx, 
    int generation_idx, double *sample, bool observer_frame){
    
    /*######################################################################
      Purpose:
        Generate one DREAM proposal for the selected chain.
      Input parameters:
        mpi, MPI state and random-number-generator states.
        dream, DREAM crossover and proposal work arrays.
        params, model parameter bounds and proposal scales.
        npairs, number of chain pairs used for the differential jump.
        chains, current states of all chains.
        chain_idx, index of the chain being updated.
        generation_idx, current generation index.
      Output parameters:
        sample, generated proposal after enforcing parameter bounds.
        observer_frame, true for a single view using its own magnetic frame.
      Return:
        Index of the crossover value used for the proposal.
     ######################################################################*/
    
    int cr_idx = Sample_Cr(dream, mpi);

    int njump = Dream_Dim(mpi, dream, cr_idx);

    Dream_Diff(mpi, chains, chain_idx, npairs, njump,
        dream->jump_dims, dream->diff);

    int i, param_idx;
    double gamma; 

    for(i=0; i<njump; i++){    
      dream->scale_noise[i]=(RNG_UNIFORM(mpi->rank_rng)-0.5)*0.1;
      dream->additive_noise[i]=RNG_GAUSS(mpi->rank_rng) 
          *params->proposal_scale[dream->jump_dims[i]]*1e-5;
    }
      
    for(param_idx=0; param_idx<params->npar; param_idx++){
      sample[param_idx] = chains[chain_idx][param_idx];
    }
    
    if(generation_idx%5==0){
      gamma = 1.0;
    }else{
      gamma = 2.38/sqrt(2.0*npairs*params->npar);
    }
    
    for(i=0; i<njump; i++){
      sample[dream->jump_dims[i]] += dream->diff[i]*(1.0
          +dream->scale_noise[i])*gamma 
          +dream->additive_noise[i]; 
    }

    if(Bounds_Enforce(sample, params, observer_frame) != 0) return -1;
    
    return cr_idx;
}

/*--------------------------------------------------------------------------------*/

int INIT_DREAM(STRUCT_MPI *mpi, STRUCT_DREAM *dream, STRUCT_PARA *params,
    STRUCT_MULTIVIEW *multiview){

    /*######################################################################
      Purpose:
        Initialize all per-profile state required by the DREAM sampler.
      Input parameters:
        mpi, initialized MPI island layout and random-number-generator 
          states.
        dream, zero-initialized or previously used DREAM state.
        params, initialized joint parameter layout.
        multiview, view-local models and observed profiles.
      Output parameters:
        dream, with the first chain generation and likelihoods 
          initialized.
        params, with DREAM bounds, proposal scales, and policies 
          initialized.
        multiview, with every profile and inverse-noise array initialized.
      Return:
        0 on success; 1 for a rejected low-intensity profile; -1 for invalid
        configuration or allocation failure.
     ######################################################################*/

    dream->retained_generations = 0;
    dream->best_generation = dream->best_chain = -1;
    const int nmodel = params->nmodel;
    if(mpi->is_master || !mpi->rank_rng) return -1;

    for(int iview=0; iview<multiview->nviews; iview++){
      STRUCT_STK *stokes = &multiview->stokes[iview];
      int status = Profile_Prepare(stokes, &multiview->view_params[iview]);

      if(status != 0) return status;

      for(int local_index=3;
          local_index<multiview->view_params[iview].nmodel; local_index++){
        int joint_index = (multiview->model_offset[iview]+local_index-3);
        memcpy(params->limits[joint_index],
            multiview->view_params[iview].limits[local_index],
            sizeof(params->limits[joint_index]));
      }
    }

    int nfree = 0;
    for(int imodel=0; imodel<nmodel; imodel++){
      if(params->inv[imodel]) nfree++;
    }

    if(nfree < 1) return -1;

    if(!params->bounds){
      params->bounds = (double **)malloc(
          (size_t)nfree*sizeof(*params->bounds));
      if(!params->bounds) return -1;
      params->bounds[0] = (double *)malloc(
          (size_t)nfree*2*sizeof(**params->bounds));
      if(!params->bounds[0]){
        free(params->bounds);
        params->bounds = NULL;
        return -1;
      }
      for(int ipar=1; ipar<nfree; ipar++){
        params->bounds[ipar] = params->bounds[0]+ipar*2;
      }
    }

    if(!params->proposal_scale){
      params->proposal_scale = (double *)malloc(
          (size_t)nfree*sizeof(*params->proposal_scale));
    }

    if(!params->narrower_guess){
      params->narrower_guess = (bool *)malloc(
          (size_t)nfree*sizeof(*params->narrower_guess));
    }

    if(!params->free_index){
      params->free_index = (int *)malloc(
          (size_t)nfree*sizeof(*params->free_index));
    }

    if(!params->proposal_scale || !params->narrower_guess
        || !params->free_index) return -1;

    params->npar = nfree;
    dream->nparams = nfree;
    params->bx_free_index = -1;
    params->by_free_index = -1;
    int ifree = 0;

    for(int imodel=0; imodel<nmodel; imodel++){
      if(params->limits[imodel][0] > params->limits[imodel][1]) return -1;

      if(params->kind[imodel] != PARAM_CONTINUUM && !params->inv[imodel] 
          && (params->value_const[imodel] 
          < params->limits[imodel][0] || params->value_const[imodel] 
          > params->limits[imodel][1])) return -1;

      if(params->inv[imodel]){
        params->free_index[ifree] = imodel;
        if(imodel == 1) params->bx_free_index = ifree;
        if(imodel == 2) params->by_free_index = ifree;
        params->narrower_guess[ifree] = 
            params->kind[imodel] == PARAM_CONTINUUM
            || params->kind[imodel] == PARAM_BETA
            || params->kind[imodel] == PARAM_DOPPLER;
        ifree++;
      }
    }

    for(int ipar=0; ipar<nfree; ipar++){
      int imodel = params->free_index[ipar];
      const double lower = params->limits[imodel][0];
      const double upper = params->limits[imodel][1];
      const double width = upper-lower;

      if(!isfinite(lower) || !isfinite(upper) || !isfinite(width)
          || width < 0.0 || !isfinite(2.0*width)) return -1;

      params->bounds[ipar][0] = lower;
      params->bounds[ipar][1] = upper;
      params->proposal_scale[ipar] = 1e-3*width;
    }

    return Chain_Init_Dream(mpi, dream, params, multiview);
}

/*--------------------------------------------------------------------------------*/

int DREAM(STRUCT_MPI *mpi, STRUCT_DREAM *dream, STRUCT_PARA *params,
    STRUCT_MULTIVIEW *multiview, STRUCT_INV_IO *input,
    const STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Run the DREAM Markov-chain Monte Carlo sampler.
      Input parameters:
        mpi, MPI island layout and random-number-generator states.
        dream, DREAM state, history buffers, and crossover statistics.
        params, model parameters, bounds, and proposal scales.
        multiview, all observed Stokes profiles used by the likelihood.
        input, sample-file layout and parallel file handle.
        subset, coordinates of the profile being inverted.
      Output parameters:
        dream, updated samples, likelihoods, and crossover statistics.
        params, proposal scales updated after burn-in when enabled.
      Return:
        Best-chain index on success; -1 for invalid state, allocation, or MPI
        failure; -2 when a non-finite numerical result is detected.
     ######################################################################*/


    double ***chains = TENSOR_DBL(dream->chains);
    double **likelihood = MAT_DBL(dream->likelihood);

    DREAM_VERBOSE(mpi, 2, "DREAM: burn-in up to %d generations, "
        "%d sampling generations, %d chains.", dream->burnin_generations,
        dream->sampling_generations, mpi->total_chains);

    bool Converged = false;

    int npairs, cr_idx;
    int count_sample=0, count_accept=0, tot_sample=0, tot_accept=0;
    int chain_idx=0, generation_idx, param_idx;
    int burnin_phase, best_chain = 0, last_generation = 0;

    double proposed_likelihood, best_likelihood;
    double sample[params->npar], rhat[params->npar];
    double best_sample[params->npar];
    double stddev[params->npar], mean[params->npar];

    int psrf_indices[params->npar], npsrf = 0;
    int psrf_generation = -1;

    bool psrf_available = false;
    dream->retained_generations = 0;
    best_likelihood = -INFINITY;

    for(param_idx=0; param_idx<params->npar; param_idx++){
      if(params->kind[params->free_index[param_idx]] <= PARAM_VLOS){
        psrf_indices[npsrf++] = param_idx;
      }
    }

    int init_status = Init_Cr(dream);
    if(mpi->island_size > 1){
      MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &init_status, 1,
          MPI_INT, MPI_MIN, mpi->island_comm),
          "synchronize crossover initialization");
    }

    if(init_status != 0){
      goto failed;
    }

    if(mpi->island_size > 1){
      if(DREAM_Allgather(chains[0], likelihood[0], mpi, params->npar) != 0){
        goto failed;
      }
    }

    for(burnin_phase = 0; burnin_phase<2; burnin_phase++){

      int phase_generations = burnin_phase == 0
          ? dream->burnin_generations+1 : dream->sampling_generations;

      count_sample=0;
      count_accept=0;
      last_generation = 0;

      for(generation_idx=1; generation_idx<phase_generations;
          generation_idx++){
        int curr_slot = generation_idx%dream->history_size;
        int prev_slot = (generation_idx-1)%dream->history_size;
        int numerical_error = 0;
        const bool adapt_crossover = dream->ncr > 1 && burnin_phase == 0
            && dream->update_crossover && generation_idx < 1500;

        if(adapt_crossover && Chains_STD_Single(mpi->total_chains,
            generation_idx-1, generation_idx-1, params->npar, chains,
            dream->history_size, stddev, mean) != 0) numerical_error = -1;
        for(chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end; 
            chain_idx++){
         
          npairs = Sample_PairNum(dream->max_pairs, mpi);
          cr_idx = Dream_Sample(mpi, dream, params, npairs, 
              chains[prev_slot], chain_idx, generation_idx, sample,
              multiview->nviews == 1 && multiview->target.use_view0);
          count_sample++;

          if(cr_idx < 1){
            numerical_error = -1;
            likelihood[curr_slot][chain_idx] =
                likelihood[prev_slot][chain_idx];
            for(param_idx=0; param_idx<params->npar; param_idx++){
              chains[curr_slot][chain_idx][param_idx] =
                  chains[prev_slot][chain_idx][param_idx];
            }
            continue;
          }

          proposed_likelihood = Likelihood_Log_Joint(sample, multiview);
          
          if(isfinite(proposed_likelihood) && log(RNG_UNIFORM(mpi->rank_rng))< 
              (proposed_likelihood-likelihood[prev_slot][chain_idx])){    
            count_accept++;
            likelihood[curr_slot][chain_idx] = proposed_likelihood;
            for(param_idx=0; param_idx<params->npar; param_idx++){
              chains[curr_slot][chain_idx][param_idx] = sample[param_idx];
            }
                  
          }else{
            likelihood[curr_slot][chain_idx] = 
                likelihood[prev_slot][chain_idx];

            for(param_idx=0; param_idx<params->npar; param_idx++){
              chains[curr_slot][chain_idx][param_idx] = 
                  chains[prev_slot][chain_idx][param_idx];
            }
          }

          if(adapt_crossover && numerical_error == 0){
            Cr_distance(dream, chain_idx, generation_idx, cr_idx, stddev);
          }
        }

        if(mpi->island_size > 1){
          MPI_REQUIRE_SUCCESS(MPI_Allreduce(MPI_IN_PLACE, &numerical_error,
              1, MPI_INT, MPI_MIN, mpi->island_comm),
              "synchronize proposal numerical status");
        }

        if(numerical_error != 0){
          Free_Dream(dream);
          return -2;
        }

        if(mpi->island_size > 1){
          if(DREAM_Allgather(chains[curr_slot], likelihood[curr_slot], mpi,
              params->npar) != 0){
            goto failed;
          }
        }

        last_generation = generation_idx;

        if(burnin_phase == 1
            && (generation_idx+1)%dream->history_size == 0){
          int first_generation = generation_idx+1-dream->history_size;
          if(SAMPLE_WRITE_BLOCK(input, dream, params, mpi, subset,
              first_generation, dream->history_size) != 0){
            goto failed;
          }
        }

        if(burnin_phase == 0){
          for(chain_idx=0; chain_idx<mpi->total_chains; chain_idx++){
            if(likelihood[curr_slot][chain_idx] > best_likelihood){
              best_likelihood = likelihood[curr_slot][chain_idx];
              best_chain = chain_idx;
              for(param_idx=0; param_idx<params->npar; param_idx++){
                best_sample[param_idx] = chains[curr_slot][chain_idx][param_idx];
              }
            }
          }
        }

        if(generation_idx%500 == 0){
          DREAM_VERBOSE(mpi, 2, "DREAM generation: %d", generation_idx);
          if(LOG_FLUSH() != 0) LOG_ERROR(ERR_LVL_WARNING, "DREAM",
              "Failed to flush progress log.");
        }

        if(generation_idx%30 == 0 && burnin_phase == 0){

          int psrf_status = npsrf > 0 && generation_idx >= DREAM_PSRF_START
              ? PSRF(mpi, chains, generation_idx, psrf_indices,
                  npsrf, dream->history_size, rhat) : -1;

          if(psrf_status == 0){
            psrf_available = true;
            psrf_generation = generation_idx;
          }

          if(psrf_status == 0){
            Converged = true;   
            for(param_idx=0; param_idx<npsrf; param_idx++){
              if(!(rhat[param_idx] < rhat_limit)){
                Converged = false;          
                break;
              }          
            }
          }

          if(Converged){
            DREAM_VERBOSE(mpi, 3,
                "Best burn-in chain: chain=%d, log likelihood=%e",
                best_chain, best_likelihood);
            if(mpi->island_rank == 0 && mpi->verbose_level >= 3){
              LOG_WRITE("Burn-in finished. Best-fit parameters:", true, true);
              for(param_idx = 0; param_idx<params->npar;param_idx++){
                snprintf(message_buffer, sizeof(message_buffer), 
                    "parameter %d: %e", param_idx, best_sample[param_idx]);
                LOG_WRITE(message_buffer, true, true);
              }
              snprintf(message_buffer, sizeof(message_buffer), 
                  "Log likelihood: %e", best_likelihood);
              LOG_WRITE(message_buffer, true, true);
            }
            break;
          }

          if(dream->ncr > 1 && dream->update_crossover &&generation_idx<1500
              && Cr_Prob(dream, mpi) != 0){
            goto failed;
          }

          if(dream->replace_outlier_chains
              && generation_idx < dream->outlier_replacement_generations
              && Rm_Outlierchain(mpi, dream, generation_idx) < 0){
            goto failed;
          }
        }
      }

      if(burnin_phase == 0){
        if(!isfinite(best_likelihood)){
          goto failed;
        }

        if(psrf_available){
          DREAM_VERBOSE(mpi, 2, "Burn-in PSRF at generation %d:", 
              psrf_generation);
          for(int selected_idx=0; selected_idx<npsrf; selected_idx++){
            int free_idx = psrf_indices[selected_idx];
            int model_idx = params->free_index[free_idx];
            char name[64];
            MODEL_PARAMETER_NAME(params, model_idx, name, sizeof(name));
            DREAM_VERBOSE(mpi, 2, "  %s: R-hat = %.6f", name, 
                rhat[selected_idx]);
          }
        }else{
          DREAM_VERBOSE(mpi, 2, "%s", 
              "Burn-in PSRF unavailable: no successful PSRF evaluation " 
              "was completed.");
        }
        if(!Converged){
          DREAM_VERBOSE(mpi, 2, "Burn-in reached its maximum of %d "
              "generations without satisfying the PSRF threshold; "
              "continuing to sampling.", dream->burnin_generations);
        }
      }

      if(dream->update_proposal_noise && burnin_phase == 0){
        int begin_stats = last_generation*3/4;
        if(last_generation-begin_stats+1 > dream->history_size){
          begin_stats = last_generation+1-dream->history_size;
        }
        
        if(Chains_STD(mpi, begin_stats, last_generation, params->npar,
            chains, dream->history_size, stddev, mean) != 0){
          goto failed;
        }

        if(mpi->island_rank == 0 && mpi->verbose_level >= 4){
          for(param_idx = 0; param_idx<params->npar; param_idx++){
            snprintf(message_buffer, sizeof(message_buffer), 
                "parameter %d: best=%e, mean=%e, std=%e, normalized std=%e", 
                param_idx, best_sample[param_idx],
                mean[param_idx], stddev[param_idx], stddev[param_idx] 
                /(params->bounds[param_idx][1] 
                -params->bounds[param_idx][0]));
            LOG_WRITE(message_buffer, true, true);
          }
        }

        for(param_idx = 0; param_idx<params->npar; param_idx++){
          if(stddev[param_idx]<params->proposal_scale[param_idx]){
            params->proposal_scale[param_idx] = stddev[param_idx];
          }
        }
      }

      if(burnin_phase == 0){
        int final_slot = last_generation%dream->history_size;
        for(chain_idx=mpi->chain_begin; chain_idx<=mpi->chain_end; 
            chain_idx++){
          for(param_idx = 0; param_idx<params->npar;param_idx++){
            chains[0][chain_idx][param_idx] = 
                chains[final_slot][chain_idx][param_idx];
          }
          likelihood[0][chain_idx] = 
              likelihood[final_slot][chain_idx];
        }

        if(mpi->island_size > 1){
          if(DREAM_Allgather(chains[0], likelihood[0], mpi,
              params->npar) != 0){
            goto failed;
          }
        }
      
      }else{
        dream->retained_generations = last_generation+1;
        int remaining_generations = dream->retained_generations
            %dream->history_size;
        if(remaining_generations > 0){
          int first_generation = dream->retained_generations
              -remaining_generations;
          if(SAMPLE_WRITE_BLOCK(input, dream, params, mpi, subset,
              first_generation, remaining_generations) != 0){
            goto failed;
          }
        }

        int history_count = dream->retained_generations<dream->history_size 
            ? dream->retained_generations : dream->history_size;
        int begin_generation = dream->retained_generations-history_count;
        int best_generation = begin_generation;
        best_chain = 0;
        if(mpi->island_rank == 0){
          for(int retained_generation=begin_generation; 
              retained_generation<=last_generation; retained_generation++){
            int slot = retained_generation%dream->history_size;
            for(chain_idx=0; chain_idx<mpi->total_chains; chain_idx++){
              int best_slot = best_generation%dream->history_size;
              if(likelihood[slot][chain_idx] 
                  > likelihood[best_slot][best_chain]){
                best_generation = retained_generation;
                best_chain = chain_idx;
              }
            }
          }
        }

        if(mpi->island_size > 1){
          MPI_REQUIRE_SUCCESS(MPI_Bcast(&best_generation, 1, MPI_INT, 0,
              mpi->island_comm), "broadcast best generation");
          MPI_REQUIRE_SUCCESS(MPI_Bcast(&best_chain, 1, MPI_INT, 0,
              mpi->island_comm), "broadcast best chain");
        }

        dream->best_generation = best_generation;
        dream->best_chain = best_chain;
        int best_slot = best_generation%dream->history_size;
        best_likelihood = likelihood[best_slot][best_chain];

        for(param_idx=0; param_idx<params->npar; param_idx++){
          best_sample[param_idx] = chains[best_slot][best_chain][param_idx];
        }

        DREAM_VERBOSE(mpi, 2, 
            "Sampling finished: generation=%d, best generation=%d, " 
            "best chain=%d, log likelihood=%e", last_generation, 
            best_generation, best_chain, best_likelihood);
            
        if(mpi->island_rank == 0 && mpi->verbose_level >= 2){
          double best_model[MAX_MODEL_PARAMS];
          for(int model_idx=0; model_idx<params->nmodel; model_idx++){
            best_model[model_idx] = params->value_const[model_idx];
          }
          for(param_idx=0; param_idx<params->npar; param_idx++){
            best_model[params->free_index[param_idx]] = best_sample[param_idx];
          }
          LOG_WRITE("Best-fit model parameters:", true, true);
          for(int model_idx=0; model_idx<params->nmodel; model_idx++){
            char name[64];
            MODEL_PARAMETER_NAME(params, model_idx, name, sizeof(name));
            DREAM_VERBOSE(mpi, 2, "  %s = %.10e%s", name, 
                best_model[model_idx], 
                params->inv[model_idx] ? "" : " (fixed)");
          }
        }
      }

      MPI_REQUIRE_SUCCESS(MPI_Allreduce(&count_sample, &tot_sample, 1,
          MPI_INT, MPI_SUM, mpi->island_comm), "reduce proposal count");
      MPI_REQUIRE_SUCCESS(MPI_Allreduce(&count_accept, &tot_accept, 1,
          MPI_INT, MPI_SUM, mpi->island_comm), "reduce acceptance count");

      DREAM_VERBOSE(mpi, 2, 
          "%s acceptance probability: %.2f%% (%d accepted / %d proposed).", 
          burnin_phase == 0 ? "Burn-in" : "Sampling", 
          tot_sample > 0 ? tot_accept*100.0/tot_sample : 0.0, 
          tot_accept, tot_sample);

      input->diagnostics_buffer[burnin_phase] = tot_sample > 0
          ? (double)tot_accept/tot_sample : 0.0;
      if(burnin_phase == 0) input->diagnostics_buffer[2] = last_generation;

    }

    return best_chain;

failed:
    Free_Dream(dream);
    return -1;
}

/*--------------------------------------------------------------------------------*/

int Free_Dream(STRUCT_DREAM *dream){
    
    /*######################################################################
      Purpose:
        Release reusable crossover and proposal work arrays.
      Input parameters:
        dream, DREAM state whose allocated members will be released.
      Output parameters:
        dream, with owned buffers released and allocation descriptors cleared.
      Return:
        0 on success.
     ######################################################################*/

    if(!dream) return -1;

    free(dream->crossover);
    free(dream->probabilities);
    free(dream->delta);
    free(dream->delta_sum);
    free(dream->delta_total);
    free(dream->counts);
    free(dream->counts_sum);
    free(dream->counts_total);
    free(dream->jump_dims);
    free(dream->diff);
    free(dream->scale_noise);
    free(dream->additive_noise);

    dream->crossover = NULL;
    dream->probabilities = NULL;
    dream->delta = NULL;
    dream->delta_sum = NULL;
    dream->delta_total = NULL;
    dream->counts = NULL;
    dream->counts_sum = NULL;
    dream->counts_total = NULL;
    dream->jump_dims = NULL;
    dream->diff = NULL;
    dream->scale_noise = NULL;
    dream->additive_noise = NULL;
    dream->work_ncr = dream->work_nparams = 0;
   
    return 0;
}

/*--------------------------------------------------------------------------------*/
