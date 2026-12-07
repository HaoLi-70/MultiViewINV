#pragma once

/*--------------------------------------------------------------------------------*/

static inline void SUM_ADD(double value, double *sum, double *correction){

    /*######################################################################
      Purpose:
        Add one value using Kahan compensated summation.
      Input parameters:
        value, next term to accumulate.
      Input/output parameters:
        sum, running sum, initially zero.
        correction, accumulated rounding correction, initially zero.
    ######################################################################*/

    double corrected = value-*correction;
    double updated = *sum+corrected;
    *correction = (updated-*sum)-corrected;
    *sum = updated;
}

/*--------------------------------------------------------------------------------*/
