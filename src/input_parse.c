#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "input_parse.h"
#include "string_utils.h"

/*--------------------------------------------------------------------------------*/

static bool PARSE_INT_TOKEN(const char **cursor, int *value){

    /*######################################################################
      Purpose:
        Parse one base-10 integer in the range of int and advance the input 
        cursor.
      Input parameters:
        cursor, address of the current position in the input string.
      Output parameters:
        cursor, advanced to the first unparsed character.
        value, parsed integer value.
      Return:
        true on success; false for a missing or out-of-range value.
    ######################################################################*/

    char *end;
    errno = 0;
    long parsed = strtol(*cursor, &end, 10);

    if(end == *cursor || errno == ERANGE
        || parsed < INT_MIN || parsed > INT_MAX) return false;

    *cursor = end;
    *value = (int)parsed;

    return true;
}

/*--------------------------------------------------------------------------------*/

static bool PARSE_DOUBLE_TOKEN(const char **cursor, double *value){

    /*######################################################################
      Purpose:
        Parse one finite double value and advance the input cursor.
      Input parameters:
        cursor, address of the current position in the input string.
      Output parameters:
        cursor, advanced to the first unparsed character.
        value, parsed finite value.
      Return:
        true on success; false for an invalid or out-of-range value.
    ######################################################################*/

    char *end;
    errno = 0;
    double parsed = strtod(*cursor, &end);

    if(end == *cursor || errno == ERANGE || !isfinite(parsed)) return false;

    *cursor = end;
    *value = parsed;

    return true;
}

/*--------------------------------------------------------------------------------*/

static bool PARSE_COMMA(const char **cursor){

    /*######################################################################
      Purpose:
        Consume optional whitespace followed by one comma separator.
      Input parameters:
        cursor, address of the current position in the input string.
      Output parameters:
        cursor, advanced past the comma when present.
      Return:
        true when a comma is consumed; false otherwise.
    ######################################################################*/

    while(isspace((unsigned char)**cursor)) (*cursor)++;
    if(**cursor != ',') return false;
    (*cursor)++;
    
    return true;
}

/*--------------------------------------------------------------------------------*/

bool PARSE_INT(const char *text, int *value){

    /*######################################################################
      Purpose:
        Parse a complete integer value.
      Input parameters:
        text, input text to parse.
      Output parameters:
        value, parsed integer.
      Return:
        true on success; false when the text is not a valid int.
    ######################################################################*/

    const char *cursor = text;
    if(!PARSE_INT_TOKEN(&cursor, value)) return false;
    while(isspace((unsigned char)*cursor)) cursor++;
    return *cursor == '\0';
}

/*--------------------------------------------------------------------------------*/

bool PARSE_DOUBLE(const char *text, double *value){

    /*######################################################################
      Purpose:
        Parse a complete finite double.
      Input parameters:
        text, input text to parse.
      Output parameters:
        value, parsed double value.
      Return:
        true on success; false when the complete value is invalid.
    ######################################################################*/

    const char *cursor = text;
    if(!PARSE_DOUBLE_TOKEN(&cursor, value)) return false;
    
    while(isspace((unsigned char)*cursor)) cursor++;

    return *cursor == '\0';
}

/*--------------------------------------------------------------------------------*/

bool PARSE_DOUBLE_LIST(const char *text, double *values, int count){

    /*######################################################################
      Purpose:
        Parse a fixed-length list of finite comma-separated double values.
      Input parameters:
        text, input text to parse.
        count, required number of values.
      Output parameters:
        values, parsed values in input order.
      Return:
        true on success; false for invalid arguments, syntax, value count,
        or trailing characters.
    ######################################################################*/

    if(!text || !values || count < 1) return false;
    const char *cursor = text;
    for(int i=0; i<count; i++){
      if(!PARSE_DOUBLE_TOKEN(&cursor, &values[i])) return false;
      if(i+1 < count && !PARSE_COMMA(&cursor)) return false;
    }
    while(isspace((unsigned char)*cursor)) cursor++;
    return *cursor == '\0';
}

/*--------------------------------------------------------------------------------*/

bool PARSE_INT_LIST(const char *text, int *values, int count){

    /*######################################################################
      Purpose:
        Parse a fixed-length list of comma-separated values in the range of
        int.
      Input parameters:
        text, input text to parse.
        count, required number of values.
      Output parameters:
        values, parsed integers in input order.
      Return:
        true on success; false for invalid arguments, syntax, value count,
        range, or trailing characters.
    ######################################################################*/

    if(!text || !values || count < 1) return false;
    const char *cursor = text;
    for(int i=0; i<count; i++){
      int parsed;
      if(!PARSE_INT_TOKEN(&cursor, &parsed)) return false;
      values[i] = (int)parsed;
      if(i+1 < count && !PARSE_COMMA(&cursor)) return false;
    }
    while(isspace((unsigned char)*cursor)) cursor++;
    return *cursor == '\0';
}

/*--------------------------------------------------------------------------------*/

bool INDEXED_KEY(const char *key, const char *prefix, int *index){

    /*######################################################################
      Purpose:
        Match a keyword prefix followed by a complete integer index.
      Input parameters:
        key, keyword to examine.
        prefix, required prefix text.
      Output parameters:
        index, parsed suffix index when the keyword matches.
      Return:
        true for a valid indexed keyword; false otherwise.
    ######################################################################*/

    size_t prefix_length = strlen(prefix);
    if(strncmp(key, prefix, prefix_length) != 0) return false;

    const char *cursor = key+prefix_length;
    int parsed;

    if(!PARSE_INT_TOKEN(&cursor, &parsed) || *cursor != '\0') return false;

    *index = (int)parsed;
    
    return true;
}

/*--------------------------------------------------------------------------------*/

int PARSE_ANGLE_DEGREES(const char *value, double *radians){

    /*######################################################################
      Purpose:
        Parse one finite angle in degrees and convert it to radians.
      Input parameters:
        value, angle text.
      Output parameters:
        radians, parsed angle expressed in radians.
      Return:
        0 on success; -1 for invalid input or trailing characters.
    ######################################################################*/

    static const double L_Pi = 3.14159265358979323846;
    double degrees;
    if(!PARSE_DOUBLE(value, &degrees)) return -1;
    *radians = degrees*(L_Pi/180.0);

    return 0;
}

/*--------------------------------------------------------------------------------*/

int INVERSION_VALUE(const char *text, bool *invert, double *value){

    /*######################################################################
      Purpose:
        Parse an inversion switch or a fixed model-parameter value.
      Input parameters:
        text, YES, NO,value, or a standalone fixed numeric value.
      Output parameters:
        invert, whether the parameter participates in the inversion.
        value, fixed value when inversion is disabled.
      Return:
        0 on success; -1 for invalid input syntax.
    ######################################################################*/

    const char *comma = strchr(text, ',');
    char mode[Key_Length];
    size_t length = comma ? (size_t)(comma-text) : strlen(text);
    if(length >= sizeof(mode)) return -1;
    memcpy(mode, text, length);
    mode[length] = '\0';
    STR_TRIM(mode);
    STR_TOUPPER(mode);

    if(!comma && strcmp(mode, "YES") == 0){
      *invert = true;
      *value = 0.0;
      return 0;
    }
    if(comma && strcmp(mode, "NO") != 0) return -1;

    double fixed;
    if(!PARSE_DOUBLE(comma ? comma+1 : text, &fixed)) return -1;
    *invert = false;
    *value = fixed;
    return 0;
}

/*--------------------------------------------------------------------------------*/
