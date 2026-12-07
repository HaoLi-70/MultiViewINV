
#include "me_solver.h"
#include "me_geometry.h"
#include "numeric_utils.h"
#include <math.h>

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Line_Work{
    double dopp, damp, opacity, field_shift, shifted_center;
    double polarized_cos, polarized_sin, longitudinal;
}STRUCT_LINE_WORK;

/*--------------------------------------------------------------------------------*/

static const double L_C = 299792458.0;

/*--------------------------------------------------------------------------------*/

void Milne_Eddington(const double target_field[3], const double *model_values, 
    STRUCT_STK *stokes, const STRUCT_PARA *params){

    /*######################################################################
      Purpose:
        Calculate the Stokes profiles under M-E atmosphere model (normal 
        Zeeman effect)
      Input parameters:
        target_field, shared {Bz, Bx, By}; overrides the model's first 
          entries.
        model_values, complete view model; non-magnetic entries are used.
        params, initialized spectral-line and region layout.
      Input/output parameters:
        stokes, geometry/wavelength workspace receiving synthetic profiles.
      Note:
        The caller supplies an initialized workspace and validated model 
        layout. LL04 5.47, LL04 9.4 9.8, del Toro Iniesta 2003
    ######################################################################*/

    static const double L_SqrtPi = 1.77245385090551588191;

    STRUCT_FADDEEVA *faddeeva = &stokes->faddeeva;

    double local_field[3];
    Target_Field_Transform(target_field, stokes, local_field);
        
    const double bz = local_field[0];
    const double bx = local_field[1];
    const double by = local_field[2];
    const double bmod = hypot(hypot(bx, by), bz);
    const double nx = bmod > 0.0 ? bx/bmod : 0.0;
    const double ny = bmod > 0.0 ? by/bmod : 0.0;
    const double nz = bmod > 0.0 ? bz/bmod : 1.0;
    const double sin_theta_sq = nx*nx+ny*ny;
    const double cos_theta_sq_1 = nz*nz+1.0;
    const double transverse_cos = nx*nx-ny*ny;
    const double transverse_sin = 2.0*nx*ny;
    const int nw = stokes->nw;

    double *synthetic_i = stokes->synthetic;
    double *synthetic_q = synthetic_i+nw;
    double *synthetic_u = synthetic_q+nw;
    double *synthetic_v = synthetic_u+nw;

    const double *wavelength = stokes->wavelength;

    double phi[3], psi[3];

    STRUCT_LINE_WORK line_work[NUM_LINES];

    for(int iline=0; iline<params->nlines; iline++){
      const STRUCT_MELINE *line = &params->lines[iline];
      const double dopp = model_values[line->dopp_index];
      const double damp = model_values[line->damp_index];
      const double opacity = 0.5*model_values[line->eta_index];
      line_work[iline].dopp = dopp;
      line_work[iline].damp = damp;
      line_work[iline].opacity = opacity;
      line_work[iline].field_shift = bmod*line->zeeman_shift/dopp;
      line_work[iline].shifted_center = line->wavelength0
          *(1.0+model_values[3]*1e3/L_C);
      line_work[iline].polarized_cos = opacity*transverse_cos;
      line_work[iline].polarized_sin = opacity*transverse_sin;
      line_work[iline].longitudinal = opacity*nz;
    }

    for(int iregion=0; iregion<params->nregions; iregion++){
      const STRUCT_REGION *region = &params->regions[iregion];
      const double continuum = model_values[region->continuum_index];
      const double beta = model_values[region->beta_index];
      const double B0 = continuum*beta;
      const double B1 = continuum-B0;

      for(int iw=region->iw_begin; iw<=region->iw_end; iw++){
        double eta[4] = {0.0, 0.0, 0.0, 0.0};
        double rho[4] = {0.0, 0.0, 0.0, 0.0};

        for(int iline=0; iline<params->nlines; iline++){
          const STRUCT_MELINE *line = &params->lines[iline];
          if(iw < line->iw_begin || iw > line->iw_end) continue;

          const double dopp = line_work[iline].dopp;
          const double damp = line_work[iline].damp;
          const double opacity = line_work[iline].opacity;
          const double field_shift = line_work[iline].field_shift;
          const double shift_width = 1e3
              *(wavelength[iw]-line_work[iline].shifted_center)/dopp;

          for(int q=-1; q<=1; q++){
            double h = 0.0, l = 0.0;
            int iq = q+1;
            Faddeeva(shift_width+q*field_shift, damp, &h, &l, faddeeva);
            phi[iq] = h/L_SqrtPi;
            psi[iq] = l/L_SqrtPi;
          }

          const double phisum = 0.5*(phi[0]+phi[2]);
          const double phitot = phi[1]-phisum;
          const double psitot = psi[1]-0.5*(psi[0]+psi[2]);
          const double polarized_cos = line_work[iline].polarized_cos;
          const double polarized_sin = line_work[iline].polarized_sin;
          const double longitudinal = line_work[iline].longitudinal;

          eta[0] += opacity*(phi[1]*sin_theta_sq+phisum*cos_theta_sq_1);
          eta[1] += phitot*polarized_cos;
          eta[2] += phitot*polarized_sin;
          eta[3] += (phi[0]-phi[2])*longitudinal;
          rho[1] += psitot*polarized_cos;
          rho[2] += psitot*polarized_sin;
          rho[3] += (psi[0]-psi[2])*longitudinal;
        }

        double temp = 1+eta[0];
        double tempsq = temp*temp;
        double temp1 = eta[1]*eta[1]+eta[2]*eta[2]+eta[3]*eta[3];
        double temp2 = rho[1]*rho[1]+rho[2]*rho[2]+rho[3]*rho[3];
        double temp3 = eta[1]*rho[1]+eta[2]*rho[2]+eta[3]*rho[3];
        double delta = (tempsq*(tempsq-temp1+temp2)-temp3*temp3);

        double B1D = B1/delta;
        double c1 = (eta[3]*rho[2]-eta[2]*rho[3]);
        double c2 = (eta[1]*rho[3]-eta[3]*rho[1]);
        double c3 = (eta[2]*rho[1]-eta[1]*rho[2]); 
        synthetic_i[iw] = B0+B1D*(temp*(tempsq+temp2));
        synthetic_q[iw] = -B1D*(tempsq*eta[1]+temp*c1+rho[1]*temp3);
        synthetic_u[iw] = -B1D*(tempsq*eta[2]+temp*c2+rho[2]*temp3);
        synthetic_v[iw] = -B1D*(tempsq*eta[3]+temp*c3+rho[3]*temp3);
      }
    }
}

/*--------------------------------------------------------------------------------*/

static int NOISE_PREPARE(STRUCT_STK *stokes, double intensity_max){

    /*######################################################################
      Purpose:
        Prepare inverse variance after the profile has been validated.
      Input/output parameters:
        stokes, noise settings and inverse-variance buffer. GLOBAL weights
          are reused while the noise array remains immutable for this run.
      Input parameters:
        intensity_max, positive maximum Stokes I from Profile_Prepare.
      Return:
        0 on success; -1 for invalid noise or non-finite inverse variance.
    ######################################################################*/

    const int nw = stokes->nw;

    if(stokes->noise_mode == NOISE_GLOBAL && stokes->global_noise_ready){
      return 0;
    }

    if(stokes->noise_mode == NOISE_FROM_INTENSITY1){
      for(int istk=0; istk<4; istk++){
        double sigma = stokes->noise_level[istk]*intensity_max;
        if(sigma <= 0.0) return -1;
        double inv_variance = 1.0/(sigma*sigma);
        if(!isfinite(inv_variance) || inv_variance <= 0.0) return -1;
        for(int iw=0; iw<nw; iw++)
          stokes->inv_noise[istk*nw+iw] = inv_variance;
      }

    }else if(stokes->noise_mode == NOISE_FROM_INTENSITY2){
      for(int iw=0; iw<nw; iw++){
        double intensity = stokes->profile[iw];
        if(intensity <= 0.0) return -1;
        for(int istk=0; istk<4; istk++){
          double sigma = stokes->noise_level[istk]*intensity;
          if(sigma <= 0.0) return -1;
          double inv_variance = 1.0/(sigma*sigma);
          if(!isfinite(inv_variance) || inv_variance <= 0.0) return -1;
          stokes->inv_noise[istk*nw+iw] = inv_variance;
        }
      }

    }else if(stokes->noise_mode == NOISE_FROM_INTENSITY3){
      const double sqrt_intensity_max = sqrt(intensity_max);
      for(int iw=0; iw<nw; iw++){
        double intensity = stokes->profile[iw];
        if(intensity <= 0.0) return -1;
        double noise_scale = sqrt(intensity)*sqrt_intensity_max;
        for(int istk=0; istk<4; istk++){
          double sigma = stokes->noise_level[istk]*noise_scale;
          if(sigma <= 0.0) return -1;
          double inv_variance = 1.0/(sigma*sigma);
          if(!isfinite(inv_variance) || inv_variance <= 0.0) return -1;
          stokes->inv_noise[istk*nw+iw] = inv_variance;
        }
      }

    }else if(stokes->noise_mode == NOISE_PER_PIXEL
        || stokes->noise_mode == NOISE_GLOBAL){

      for(size_t i=0; i<stokes->profile_count; i++){
        double sigma = stokes->noise[i];

        if(sigma <= 0.0) return -1;

        double inv_variance = 1.0/(sigma*sigma);
        if(!isfinite(inv_variance) || inv_variance <= 0.0) return -1;

        stokes->inv_noise[i] = inv_variance;
      }

    }else return -1;
    
    stokes->global_noise_ready = stokes->noise_mode == NOISE_GLOBAL;
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int LOWER_BOUND(const double *values, int count, double target){

    /*######################################################################
      Purpose:
        Locate the first sorted value that is not smaller than target.
      Input parameters:
        values, sorted array to search.
        count, number of values in the array.
        target, lower-bound search value.
      Return:
        Index in the inclusive range 0 through count.
    ######################################################################*/

    if(!isfinite(target)) return -1;

    int left = 0, right = count;
    while(left < right){
      int middle = left+(right-left)/2;
      if(values[middle] < target) left = middle+1;
      else right = middle;
    }

    return left;
}

/*--------------------------------------------------------------------------------*/

static double MAX_ABS_PARAMETER(const STRUCT_PARA *params, int index){

    /*######################################################################
      Purpose:
        Obtain the largest possible absolute value of one model parameter.
      Input parameters:
        params, inversion controls, fixed values, and parameter bounds.
        index, model parameter index.
      Return:
        Absolute fixed value or maximum absolute bound.
    ######################################################################*/

    if(!params->inv[index]) return fabs(params->value_const[index]);

    return fmax(fabs(params->limits[index][0]), 
        fabs(params->limits[index][1]));
}

/*--------------------------------------------------------------------------------*/

int Spectral_Lines_Init(STRUCT_STK *stokes, STRUCT_PARA *params){

    /*######################################################################
      Purpose:
        Precompute the wavelength interval potentially affected by each line.
      Input parameters:
        stokes, the sorted wavelength grid.
        params, spectral lines and configured model-parameter bounds.
      Output parameters:
        params, with inclusive wavelength-index bounds for every line.
      Return:
        0 on success; -1 for non-finite interval calculations;
        -4 when a configured line does not intersect the
        observed wavelength grid.
    ######################################################################*/

    const double wing_widths = stokes->line_wing_widths;
    double max_velocity = MAX_ABS_PARAMETER(params, 3);
    double component[3];

    for(int i=0; i<3; i++){
      component[i] = MAX_ABS_PARAMETER(params, i);
    }

    double max_field = hypot(hypot(component[0], component[1]), component[2]);

    for(int iline=0; iline<params->nlines; iline++){
      STRUCT_MELINE *line = &params->lines[iline];

      double max_doppler = MAX_ABS_PARAMETER(params, line->dopp_index);
      double velocity_extent = line->wavelength0*max_velocity*1e3/L_C;
      double zeeman_extent = fabs(line->zeeman_shift)*max_field*1e-3;
      double wing_extent = wing_widths*max_doppler*1e-3;
      double extent = velocity_extent+zeeman_extent+wing_extent;

      if(!isfinite(extent)) return -1;

      int begin = LOWER_BOUND(stokes->wavelength, stokes->nw, 
          line->wavelength0-extent);
      int end = LOWER_BOUND(stokes->wavelength, stokes->nw, 
          line->wavelength0+extent);

      if(begin < 0 || end < 0) return -1;

      if(end < stokes->nw && stokes->wavelength[end] <= 
          line->wavelength0+extent) end++;

      int global_end = end-1;

      line->iw_begin = begin;
      line->iw_end = global_end;

      if(line->iw_begin >= stokes->nw || line->iw_end < 0 
          || line->iw_begin > line->iw_end) return -4;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

static void VELOCITY_INITIAL_ESTIMATE(const STRUCT_STK *stokes,
    STRUCT_PARA *params, const double region_max[NUM_REGIONS]){

    /*######################################################################
      Purpose:
        Estimate Vlos from absorption-weighted Stokes I wavelength centroids.
      Input parameters:
        stokes, validated observed profiles and increasing wavelength grid.
        region_max, positive regional maxima from Profile_Prepare.
      Input/output parameters:
        params, initialization interval formed by intersecting configured
          Vlos bounds with a valid centroid estimate +/-5 km/s.
    ######################################################################*/

    params->initial_vlos_valid = false;
    if(!params->inv[3]) return;

    double weighted_velocity = 0.0, total_area = 0.0;

    for(int iline=0; iline<params->nlines; iline++){

      const double center = params->lines[iline].wavelength0;
      double lower = -INFINITY, upper = INFINITY;

      for(int j=0; j<params->nlines; j++){
        double other = params->lines[j].wavelength0;
        if(other < center) lower = fmax(lower, 0.5*(other+center));
        if(other > center) upper = fmin(upper, 0.5*(other+center));
      }

      int selected_region = -1;
      double nearest_distance = INFINITY;

      for(int r=0; r<params->nregions; r++){
        const STRUCT_REGION *region = &params->regions[r];

        if(region->iw_end < params->lines[iline].iw_begin
            || region->iw_begin > params->lines[iline].iw_end) continue;

        double distance = fmax(0.0, fmax(stokes->wavelength[region->iw_begin]
            -center, center-stokes->wavelength[region->iw_end]));

        if(distance < nearest_distance){ 
          nearest_distance = distance; 
          selected_region = r; 
        }
      }

      if(selected_region < 0) continue;
      const STRUCT_REGION *region = &params->regions[selected_region];
      const STRUCT_MELINE *line = &params->lines[iline];
      const double continuum = region_max[selected_region];
      int begin = region->iw_begin > line->iw_begin
          ? region->iw_begin : line->iw_begin;
      int end = region->iw_end < line->iw_end
          ? region->iw_end : line->iw_end;
      while(begin <= end && stokes->wavelength[begin] < lower) begin++;
      while(end >= begin && stokes->wavelength[end] >= upper) end--;
      if(end-begin+1 < 3) continue;

      double area = 0.0, moment = 0.0;

      for(int iw=begin; iw<=end; iw++){
        double wavelength = stokes->wavelength[iw];

        double width = 0.0;

        if(iw > begin)
          width += 0.5*(wavelength-stokes->wavelength[iw-1]);
        if(iw < end)
          width += 0.5*(stokes->wavelength[iw+1]-wavelength);

        double weight = fmax(0.0, 1.0-stokes->profile[iw]/continuum)*width;
        area += weight;
        moment += weight*(wavelength-center);
      }

      if(area <= 0.0 || !isfinite(area)
          || !isfinite(moment)) continue;

      double velocity = (L_C*1e-3/center)*(moment/area);
      if(!isfinite(velocity)) continue;

      weighted_velocity += area*velocity;
      total_area += area;
    }
    
    if(total_area <= 0.0 || !isfinite(total_area)
        || !isfinite(weighted_velocity)) return;

    double velocity = weighted_velocity/total_area;
    if(!isfinite(velocity)) return;

    double lower_bound = fmax(params->limits[3][0], velocity-5.0);
    double upper_bound = fmin(params->limits[3][1], velocity+5.0);
    if(lower_bound >= upper_bound) return;

    params->initial_vlos_bounds[0] = lower_bound;
    params->initial_vlos_bounds[1] = upper_bound;
    params->initial_vlos_valid = true;
}

/*--------------------------------------------------------------------------------*/

int Profile_Prepare(STRUCT_STK *stokes, STRUCT_PARA *params){
  
    /*######################################################################
      Purpose:
        Validate a profile, derive continuum and velocity initialization,
        and prepare noise weights with one shared profile validation pass.
      Input parameters:
        stokes, a structure storing the Stokes profiles.
        params, model parameter limits to update for this profile.
      Output parameters:
        params, with per-region continuum limits derived from Stokes I.
        stokes, with inverse-noise weights initialized or reused.
      Return:
        0 on success; 1 for a non-positive regional mean intensity;
        -1 for invalid profile, derived limits, or noise.
    ######################################################################*/

    const double *profile_i = stokes->profile;

    for(size_t i=0; i<stokes->profile_count; i++){
      if(!isfinite(stokes->profile[i])) return -1;
    }

    double region_max[NUM_REGIONS], intensity_max = 0.0;
    
    for(int iregion=0; iregion<params->nregions; iregion++){
      const STRUCT_REGION *region = &params->regions[iregion];
      double i_sum = 0.0, correction = 0.0, i_max = 0.0;
      int count = region->iw_end-region->iw_begin+1;

      for(int iw=region->iw_begin; iw<=region->iw_end; iw++){
        if(i_max < profile_i[iw]) i_max = profile_i[iw];
        SUM_ADD(profile_i[iw], &i_sum, &correction);
      }

      double i_mean = i_sum/count;

      if(!isfinite(i_mean)) return -1;
      if(i_mean <= 0.0) return 1;

      region_max[iregion] = i_max;
      intensity_max = fmax(intensity_max, i_max);
      int continuum_index = region->continuum_index;

      double continuum_lower = i_max*0.8;
      double continuum_upper = i_max*1.2;

      if(!isfinite(continuum_lower) || !isfinite(continuum_upper) 
          || continuum_lower <= 0.0 || continuum_lower >= continuum_upper){
        return -1;
      }

      params->limits[continuum_index][0] = continuum_lower;
      params->limits[continuum_index][1] = continuum_upper;
    }

    VELOCITY_INITIAL_ESTIMATE(stokes, params, region_max);

    return NOISE_PREPARE(stokes, intensity_max);
}

/*--------------------------------------------------------------------------------*/
