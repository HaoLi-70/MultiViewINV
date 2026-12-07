#include "likelihood.h"
#include "profile_io.h"
#include <math.h>

/*--------------------------------------------------------------------------------*/

double Likelihood_Log_Joint(const double *model_values,
    const STRUCT_MULTIVIEW *multiview){

    /*######################################################################
      Purpose:
        Expand one joint DREAM sample and evaluate every viewing direction.
      Input parameters:
        model_values, free parameters in joint DREAM order.
        multiview, observation workspaces and local model definitions.
      Return:
        Sum of the Gaussian log-likelihoods from all views.
    ######################################################################*/

    const STRUCT_PARA *joint_params = &multiview->joint_params;

    double joint_model[MAX_MODEL_PARAMS];
    int ifree = 0;
    
    for(int imodel=0; imodel<joint_params->nmodel; imodel++){
      joint_model[imodel] = joint_params->inv[imodel]
          ? model_values[ifree++] : joint_params->value_const[imodel];
    }

    double chisq = 0.0;

    for(int iview=0; iview<multiview->nviews; iview++){

      const double *view_model =
          joint_model+multiview->model_offset[iview]-3;
      STRUCT_STK *stokes = multiview->views[iview].stokes;
      Milne_Eddington(joint_model, view_model,
          stokes, multiview->views[iview].params);
      for(size_t index=0; index<stokes->profile_count; index++){
        const double diff = stokes->synthetic[index]-stokes->profile[index];
        chisq += diff*stokes->inv_noise[index]*diff;
      }
    }

    if(!isfinite(chisq)){
      return -INFINITY;
    }

    return -0.5*chisq;
}

/*--------------------------------------------------------------------------------*/
