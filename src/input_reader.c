
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "input_parse.h"
#include "input_reader.h"
#include "logger.h"
#include "me_solver.h"
#include "me_geometry.h"
#include "dream.h"
#include "profile_io.h"

/*--------------------------------------------------------------------------------*/

typedef enum MultiView_Section{
    SECTION_GLOBAL,
    SECTION_DEFAULTS,
    SECTION_SELECTED_VIEW
}MULTIVIEW_SECTION;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Config_Reader{

    const char *cursor;
    char *line;
    size_t capacity;
    char key[Key_Length];
    char *value;
    size_t value_length;

}STRUCT_CONFIG;

/*--------------------------------------------------------------------------------*/

#define IS_YES(str) (strcasecmp(str,"YES")==0)
#define IS_NO(str)  (strcasecmp(str,"NO")==0)

#define INPUT_VERBOSE(...)                                                \
    do{                                                                   \
      if(mpi->verbose_level >= 3 && mpi->world_rank == 0){                \
        snprintf(message_buffer, sizeof(message_buffer), __VA_ARGS__);    \
        LOG_WRITE(message_buffer, true, true);                            \
      }                                                                   \
    }while(0)

#define INPUT_FLAG(indx, var, desc)                                       \
    do{                                                                   \
      STR_TRIM(keywords[indx].line);                                      \
      if(!IS_YES(keywords[indx].line) && !IS_NO(keywords[indx].line)){    \
        if(mpi->world_rank == 0){                                         \
          snprintf(message_buffer, sizeof(message_buffer),                \
              "%s must be YES or NO.\n", desc);                           \
          LOG_ERROR(ERR_LVL_ERROR, rname, message_buffer);                \
        }                                                                 \
        return -1;                                                        \
      }                                                                   \
      var = IS_YES(keywords[indx].line);                                  \
      INPUT_VERBOSE("\n %s: %s", desc, var ? "Yes" : "No");               \
    }while(0)

#define PAR_BOUNDS(indx, par_indx, desc, unit)                            \
    do{                                                                   \
      if(!PARSE_DOUBLE_LIST(keywords[indx].line,                          \
          params->limits[par_indx], 2)){                                  \
        if(mpi->world_rank==0){                                           \
        snprintf(message_buffer, sizeof(message_buffer),                  \
            "Invalid lower and upper bounds for %s.\n", desc);            \
        LOG_ERROR(ERR_LVL_ERROR, rname, message_buffer);                  \
        }                                                                 \
        return -1;                                                        \
      }                                                                   \
      INPUT_VERBOSE("\n Bounds on %s: from %e to %e %s ", desc,           \
          params->limits[par_indx][0], params->limits[par_indx][1], unit);\
    }while(0)

#define PAR_INVERSION(indx, par_indx, desc)                               \
    do{                                                                   \
      if(INVERSION_VALUE(keywords[indx].line, &params->inv[par_indx],     \
          &params->value_const[par_indx]) != 0){                          \
        snprintf(message_buffer, sizeof(message_buffer),                  \
            "Invalid inversion control for %s. "                          \
            "Use YES, NO,value, or a fixed value.\n", desc);              \
        if(mpi->world_rank == 0){                                         \
          LOG_ERROR(ERR_LVL_ERROR, rname, message_buffer);                \
        }                                                                 \
        return -1;                                                        \
      }                                                                   \
      if(params->inv[par_indx]){                                          \
        INPUT_VERBOSE("\n Invert %s: Yes", desc);                         \
      }else{                                                              \
        INPUT_VERBOSE("\n Invert %s: No, fixed value: %e", desc,          \
            params->value_const[par_indx]);                               \
      }                                                                   \
    }while(0)

#define INPUT_INT_RANGE(indx, var, min_value, max_value)                  \
    do{                                                                   \
      if(!PARSE_INT(keywords[indx].line, &(var))                          \
          || (var) < (min_value) || (var) > (max_value)){                 \
        if(mpi->world_rank == 0){                                         \
          snprintf(message_buffer, sizeof(message_buffer),                \
              "%s must be an integer from %d to %d.\n",                   \
              keywords[indx].keyword, (min_value), (max_value));          \
          LOG_ERROR(ERR_LVL_ERROR, rname, message_buffer);                \
        }                                                                 \
        return -1;                                                        \
      }                                                                   \
    }while(0)

/*--------------------------------------------------------------------------------*/

const STRUCT_KEYS GLOBAL_KEYWORDS[KEY_TOTAL] = {
    [KEY_DREAM_MEMORY] = KEY_DEF("max_dream_memory_gb","8"),
    [KEY_SAMPLE_FILE_LIMIT] = KEY_DEF("max_sample_file_gb","20"),
    [KEY_VERBOSE] = KEY_DEF("verboselv","1"),
    [KEY_RESULT_PATH] = KEY_DEF("result_path","./result.fits"),
    [KEY_RUN_MODE] = KEY_DEF("run_mode","INVERT"),
    [KEY_SYNTHETIC_PATH] = KEY_DEF("synthetic_path","./fitted_stokes"),
    [KEY_CACHE_PATH] = KEY_DEF("cache_path","./cache"),
    [KEY_USE_CACHE] = KEY_DEF("use_cache","NO"),
    [KEY_SAMPLE_PATH] = KEY_DEF("sample_path","./samples.bin"),
    [KEY_NCHAINS] = KEY_DEF("num_chains","40"),
    [KEY_BURNIN_GENERATIONS] = KEY_DEF("burnin_generations","5000"),
    [KEY_SAMPLING_GENERATIONS] = KEY_DEF("sampling_generations","5000"),
    [KEY_MAX_PAIR] = KEY_DEF("max_pair","3"),
    [KEY_NCR] = KEY_DEF("ncr","3"),
    [KEY_CR_UPDATE] =  KEY_DEF("cr_update","YES"),
    [KEY_REPLACE_OUTLIER_CHAINS] = KEY_DEF("replace_outlier_chains","YES"),
    [KEY_OUTLIER_REPLACEMENT_GENERATIONS] = \
        KEY_DEF("outlier_replacement_generations",""),
    [KEY_PROPOSAL_NOISE_UPDATE] = KEY_DEF("proposal_noise_update","YES"),
    [KEY_SAMPLE_OUTPUT] = KEY_DEF("sample_output","NONE"),
    [KEY_ISLAND_SIZE] = KEY_DEF("island_size","1"),
    [KEY_SOL_BOX] = KEY_DEF("sol_box","-1, -1, -1, -1"),
    [KEY_FIELD_FRAME_LONGITUDE] = KEY_DEF("field_frame_longitude",""),
    [KEY_FIELD_FRAME_LATITUDE] = KEY_DEF("field_frame_latitude",""),
    [KEY_FIELD_FRAME_ROTATION] = KEY_DEF("field_frame_rotation",""),
    [KEY_VOIGT_PRECISION] = KEY_DEF("voigt_precision", "6"),
    [KEY_BZ_LIMIT] = KEY_DEF("Bounds_Bz","-4000, 4000"),
    [KEY_BX_LIMIT] = KEY_DEF("Bounds_Bx","-4000, 4000"),
    [KEY_BY_LIMIT] = KEY_DEF("Bounds_By","-4000, 4000"),
    [KEY_INV_BZ] = KEY_DEF("Invert_Bz", "YES"),
    [KEY_INV_BX] = KEY_DEF("Invert_Bx", "YES"),
    [KEY_INV_BY] = KEY_DEF("Invert_By", "YES")
};

/*--------------------------------------------------------------------------------*/

const STRUCT_KEYS VIEW_KEYWORDS[KEY_TOTAL] = {
    [KEY_LINES] = KEY_REQ("lines"),
    [KEY_REGION_GAP] = KEY_DEF("region_gap","20"),
    [KEY_LINE_WINGS] = KEY_DEF("line_wing_widths","20"),
    [KEY_DATA_PATH] = KEY_REQ("data_path"),
    [KEY_WAV_PATH] = KEY_DEF("wavelength_path",""),
    [KEY_NOISE_MODE] = KEY_DEF("noise_mode", "INTENSITY3"),
    [KEY_NOISE_LEVEL] = KEY_DEF("noise_level", "1e-3, 1e-3, 1e-3, 1e-3"),
    [KEY_VLOS_LIMIT] = KEY_DEF("Bounds_Vlos","-20., 20."),
    [KEY_DOPPLER_LIMIT] = KEY_DEF("Bounds_Dopp","10, 80"),
    [KEY_DAMPING_LIMIT] = KEY_DEF("Bounds_Damp","0.4, 0.8"),
    [KEY_ETA_LIMIT] = KEY_DEF("Bounds_Eta","2, 90"),
    [KEY_BETA_LIMIT] = KEY_DEF("Bounds_Beta","0.2, 0.85"),
    [KEY_INV_VLOS] = KEY_DEF("Invert_Vlos", "YES"),
    [KEY_INV_DOPPLER] = KEY_DEF("Invert_Dopp", "YES"),
    [KEY_INV_DAMPING] = KEY_DEF("Invert_Damp", "YES"),
    [KEY_INV_ETA] = KEY_DEF("Invert_Eta", "YES"),
    [KEY_INV_CONT] = KEY_DEF("Invert_Continuum", "YES"),
    [KEY_INV_BETA] = KEY_DEF("Invert_Beta", "YES")
};

/*--------------------------------------------------------------------------------*/

static int PARAMETER_LAYOUT_INIT(STRUCT_PARA *params){
  
    /*######################################################################
      Purpose:
        Build the dynamic model-parameter layout for all lines and regions.
      Input parameters:
        params, global defaults and per-line/per-region overrides.
      Output parameters:
        params, populated parameter kinds, indices, bounds, and controls.
      Return:
        0 on success; -1 when the view model exceeds its capacity.
    ######################################################################*/

    double default_limits[5][2];
    bool default_inv[5];
    double default_value[5];
    for(int i=0; i<5; i++){
      memcpy(default_limits[i], params->limits[4+i], 
          sizeof(default_limits[i]));
      default_inv[i] = params->inv[4+i];
      default_value[i] = params->value_const[4+i];
    }

    params->kind[0] = PARAM_B0;
    params->kind[1] = PARAM_B1;
    params->kind[2] = PARAM_B2;
    params->kind[3] = PARAM_VLOS;

    int index = 4;

    for(int iline=0; iline<params->nlines; iline++){
      STRUCT_MELINE *line = &params->lines[iline];
      line->dopp_index = index++;
      line->damp_index = index++;
      line->eta_index = index++;
      int indices[3] = {line->dopp_index, line->damp_index, line->eta_index};
      MODEL_PARAMETER_KIND kinds[3] = {
          PARAM_DOPPLER, PARAM_DAMPING, PARAM_ETA};
      for(int i=0; i<3; i++){
        int model_index = indices[i];
        memcpy(params->limits[model_index], default_limits[i], 
            sizeof(params->limits[model_index]));
        params->inv[model_index] = default_inv[i];
        params->value_const[model_index] = default_value[i];
        params->kind[model_index] = kinds[i];
        if(line->custom_bounds[i]){
          memcpy(params->limits[model_index], line->custom_limits[i], 
              sizeof(params->limits[model_index]));
        }
        if(line->custom_inversion[i]){
          params->inv[model_index] = line->custom_inv[i];
          params->value_const[model_index] = line->custom_value[i];
        }
      }
    }

    for(int iregion=0; iregion<params->nregions; iregion++){
      STRUCT_REGION *region = &params->regions[iregion];
      region->continuum_index = index++;
      region->beta_index = index++;
      int indices[2] = {region->continuum_index, region->beta_index};
      MODEL_PARAMETER_KIND kinds[2] = {PARAM_CONTINUUM, PARAM_BETA};
      for(int i=0; i<2; i++){
        int model_index = indices[i];
        memcpy(params->limits[model_index], default_limits[3+i], 
            sizeof(params->limits[model_index]));
        params->inv[model_index] = default_inv[3+i];
        params->value_const[model_index] = default_value[3+i];
        params->kind[model_index] = kinds[i];
        if(region->custom_bounds[i]){
          memcpy(params->limits[model_index], region->custom_limits[i], 
              sizeof(params->limits[model_index]));
        }
        if(region->custom_inversion[i]){
          params->inv[model_index] = region->custom_inv[i];
          params->value_const[model_index] = region->custom_value[i];
        }
      }
    }

    if(index > MAX_VIEW_MODEL_PARAMS) return -1;

    params->nmodel = index;
    params->npar = 0;

    for(int i=0; i<params->nmodel; i++){
      if(params->inv[i]) params->npar++;
    }
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int MODEL_LAYOUT_VALIDATE(const STRUCT_PARA *params){

    /*######################################################################
      Purpose:
        Validate numerical and physical constraints in the model layout.
      Input parameters:
        params, completed model-parameter layout.
      Return:
        0 when all parameters are valid; -1 otherwise.
    ######################################################################*/

    for(int index=0; index<params->nmodel; index++){
      double lower = params->limits[index][0];
      double upper = params->limits[index][1];
      double fixed = params->value_const[index];

      if(!isfinite(lower) || !isfinite(upper) || lower > upper
          || !isfinite(upper-lower)
          || (!params->inv[index] && !isfinite(fixed))) return -1;

      if(params->inv[index] && params->kind[index
      ] != PARAM_CONTINUUM 
          && lower == upper) return -1;
      if(!params->inv[index] && params->kind[index] != PARAM_CONTINUUM 
          && (fixed < lower || fixed > upper)) return -1;

      double physical_lower = params->inv[index] ? lower : fixed;

      switch(params->kind[index]){
        case PARAM_DOPPLER:
          if(physical_lower <= 0.0) return -1;
          break;
        case PARAM_DAMPING:
        case PARAM_ETA:
          if(physical_lower < 0.0) return -1;
          break;
        case PARAM_BETA:
          if(physical_lower < 0.0 
              || (params->inv[index] ? upper : fixed) > 1.0) return -1;
          break;
        case PARAM_CONTINUUM:
          if(!params->inv[index] && fixed <= 0.0) return -1;
          break;
        default:
          break;
      }
      
    }
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int SPECTRAL_REGIONS_INIT(STRUCT_PARA *params, STRUCT_STK *stokes){

    /*######################################################################
      Purpose:
        Split the sorted wavelength grid at gaps larger than region_gap.
      Input parameters:
        params, storage for spectral-region metadata.
        stokes, wavelength grid and configured separation threshold.
      Output parameters:
        params, populated wavelength regions and index ranges.
      Return:
        0 on success; -1 for an invalid grid; -2 for too many regions.
    ######################################################################*/

    if(stokes->nw < 2 || !isfinite(stokes->region_gap) 
        || stokes->region_gap <= 0.0) return -1;

    int region_count = 1;
    for(int iw=1; iw<stokes->nw; iw++){
      if(stokes->wavelength[iw]-stokes->wavelength[iw-1] 
          > stokes->region_gap) region_count++;
    }
    params->nregions = region_count;
    if(region_count > NUM_REGIONS) return -2;

    int region_id = 0;
    int begin = 0;
    for(int iw=1; iw<stokes->nw; iw++){
      if(stokes->wavelength[iw]-stokes->wavelength[iw-1] 
          <= stokes->region_gap) 
          continue;
      STRUCT_REGION *region = &params->regions[region_id++];
      region->iw_begin = begin;
      region->iw_end = iw-1;
      begin = iw;
    }
    STRUCT_REGION *region = &params->regions[region_id];
    region->iw_begin = begin;
    region->iw_end = stokes->nw-1;
    params->nregions = region_id+1;
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int SECTION_VIEW_ID(const char *line, int *view_id){

    /*######################################################################
      Purpose:
        Recognize a [view n] or [view_defaults] section header.
      Input parameters:
        line, trimmed section-header text.
      Output parameters:
        view_id, parsed non-negative view index for a [view n] header.
      Return:
        1 for [view n]; 0 for [view_defaults]; -1 for invalid syntax.
    ######################################################################*/

    int parsed = -1;
    int consumed = 0;
    if(sscanf(line, "[view %d]%n", &parsed, &consumed) == 1
        && consumed > 0 && parsed >= 0){
      if(view_id) *view_id = parsed;
      return 1;
    }
    return strncmp(line, "[view_defaults]", strlen("[view_defaults]")) == 0
        ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int APPEND_CONFIG_LINE(char **config, size_t *length, size_t *capacity,
    const char *line){

    /*######################################################################
      Purpose:
        Append one source line to a dynamically growing in-memory
        configuration.
      Input parameters:
        line, null-terminated line to append.
      Input/output parameters:
        config, allocated configuration buffer, resized when necessary.
        length, number of populated bytes excluding the null terminator.
        capacity, allocated buffer size in bytes.
      Return:
        0 on success; -1 for invalid input, size overflow, or allocation
        failure.
    ######################################################################*/

    if(!config || !length || !capacity || !line) return -1;

    const size_t line_length = strlen(line);

    if(line_length > SIZE_MAX-*length-2) return -1;

    const size_t required = *length+line_length+2;

    if(required > *capacity){
      size_t updated = *capacity ? *capacity : 1024;

      while(updated < required){
        if(updated > SIZE_MAX/2){ updated = required; break; }
        updated *= 2;
      }

      char *resized = realloc(*config, updated);
      if(!resized) return -1;

      *config = resized;
      *capacity = updated;
    }

    memcpy(*config+*length, line, line_length);

    *length += line_length;
    (*config)[(*length)++] = '\n';
    (*config)[*length] = '\0';

    return 0;
}

/*--------------------------------------------------------------------------------*/

static bool CONFIG_KEY_EQUALS(const char *begin, const char *equal,
    const char *name){

    /*######################################################################
      Purpose:
        Match a configuration key after ignoring surrounding whitespace.
      Input parameters:
        begin, start of the key in a valid configuration line.
        equal, position of the equals sign delimiting the key.
        name, null-terminated expected key name.
      Return:
        true for an exact, case-sensitive match; false otherwise.
      Note:
        The input range is inspected without modifying the source text.
    ######################################################################*/

    while(begin < equal && isspace((unsigned char)*begin)) begin++;

    while(equal > begin && isspace((unsigned char)equal[-1])) equal--;
    
    size_t length = (size_t)(equal-begin);

    return strlen(name) == length && strncmp(begin, name, length) == 0;
}

/*--------------------------------------------------------------------------------*/

static int CONFIG_DOCUMENT_SPLIT(STRUCT_CONFIG_DOC *document, 
    const char *text){

    /*######################################################################
      Purpose:
        Validate section headers and split one control document into global,
        default-view, and numbered-view key-value text.
      Input/output parameters:
        document, populated section buffers and nviews.
      Input parameters:
        text, complete broadcast control text.
      Return:
        0 on success; -1 for missing, invalid, duplicate, non-contiguous, 
        or out-of-range view sections, wrong geometry scope, allocation, 
        or line-reading failure.
    ######################################################################*/

    if(!document || !text) return -1;

    bool seen[MAX_VIEWS] = {false};
    int maximum = -1;
    int view_id = -1;
    MULTIVIEW_SECTION section = SECTION_GLOBAL;
    size_t lengths[MAX_VIEWS+2] = {0};
    size_t capacities[MAX_VIEWS+2] = {0};
    char *line = NULL;
    size_t capacity = 0;
    const char *cursor = text;
    ptrdiff_t read_status;
    int result = 0;

    while((read_status = CONFIG_READ_LINE(&line, &capacity, &cursor)) > 0){
      if(line[0] == '['){
        int parsed = SECTION_VIEW_ID(line, &view_id);
        if(parsed < 0 || (parsed == 1 && (view_id >= MAX_VIEWS
            || seen[view_id]))){ result = -1; break; }
        section = parsed == 0 ? SECTION_DEFAULTS : SECTION_SELECTED_VIEW;
        if(parsed == 1){
          seen[view_id] = true;
          if(view_id > maximum) maximum = view_id;
        }
        continue;
      }

      char *equal = strchr(line, '=');

      if(equal){
        const bool observer_key = CONFIG_KEY_EQUALS(line, equal,
            "observer_longitude") || CONFIG_KEY_EQUALS(line, equal,
            "observer_latitude") || CONFIG_KEY_EQUALS(line, equal,
            "stokes_rotation");

        if(observer_key && section == SECTION_GLOBAL){
          result = -1;
          break;
        }
      }

      char **destination = section == SECTION_GLOBAL ? &document->global
          : section == SECTION_DEFAULTS ? &document->view_defaults
          : &document->views[view_id];

      int slot = section == SECTION_GLOBAL ? 0
          : section == SECTION_DEFAULTS ? 1 : view_id+2;

      if(APPEND_CONFIG_LINE(destination, &lengths[slot], &capacities[slot],
          line) != 0){ 
        result = -1;
        break;
      }
    }

    free(line);
    if(read_status != -1) result = -1;
    if(result != 0 || maximum < 0) return -1;

    const int count = maximum+1;
    for(int iview=0; iview<count; iview++){
      if(!seen[iview]) return -1;
    }

    document->nviews = count;
    return 0;
}

/*--------------------------------------------------------------------------------*/

static void CONFIG_DOCUMENT_FREE(STRUCT_CONFIG_DOC *document){

    /*######################################################################
      Purpose:
        Release all separated section buffers.
      Input/output parameters:
        document, configuration document reset to zero after release.
    ######################################################################*/

    if(!document) return;
    free(document->global);
    free(document->view_defaults);

    for(int iview=0; iview<MAX_VIEWS; iview++){ 
      free(document->views[iview]);
    }

    memset(document, 0, sizeof(*document));
}

/*--------------------------------------------------------------------------------*/

static int CONFIG_READER_NEXT(STRUCT_CONFIG *reader, STRUCT_MPI *mpi){

  /*######################################################################
    Purpose:
      Read the next valid key-value line from one in-memory section.
    Input/output parameters:
      reader, text cursor and reusable line buffer.
      mpi, MPI configuration used for warnings.
    Return:
      1 for a key-value pair; 0 at end of section; -1 on read failure.
  ######################################################################*/

  ptrdiff_t read_status;
  while((read_status = CONFIG_READ_LINE(&reader->line, &reader->capacity,
      &reader->cursor)) > 0){

    char *equal = strchr(reader->line, '=');

    if(!equal || equal-reader->line <= 1) continue;

    ptrdiff_t len = equal-reader->line;

    if(len > Key_Length-1){
      if(mpi->world_rank == 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "\n Keyword is too long.\n%s\nLine skipped.\n", reader->line);
        LOG_ERROR(ERR_LVL_WARNING, "CONFIG_READER_NEXT", message_buffer);
      }
      continue;
    }

    STR_COPY(reader->key, Key_Length, reader->line, (size_t)len, true);
    STR_TRIM_RIGHT(reader->key);

    reader->value = equal+1;

    ptrdiff_t value_length = read_status-len-1;
    size_t nspace = STR_TRIM_LEFT(reader->value);
    value_length -= (ptrdiff_t)nspace;

    if(value_length > Max_Line_Length-1){
      if(mpi->world_rank == 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "\nValue for keyword %s is too long: %s\n",
            reader->key, reader->value);
        LOG_ERROR(ERR_LVL_ERROR, "CONFIG_READER_NEXT", message_buffer);
      }
      return -1;
    }

    reader->value_length = (size_t)value_length;
    return 1;
  }

  if(read_status < -1 && mpi->world_rank == 0){
    snprintf(message_buffer, sizeof(message_buffer),
        "Failed to read in-memory configuration text (status %td).\n",
        read_status);
    LOG_ERROR(ERR_LVL_ERROR, "CONFIG_READER_NEXT", message_buffer);
  }

  return read_status == -1 ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int CONFIG_GEOMETRY_VALUES(const char *text, const char *names[],
    double values[], int count, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Apply geometry angles from one already separated configuration block.
      Input parameters:
        text, null-terminated block; NULL means an empty block.
        names, angle-key names to recognize.
        count, number of angle keys.
      Input/output parameters:
        values, angles in radians, overwritten by matching keys.
      Return:
        0 on success; -1 for invalid angles or line-reading failure.
    ######################################################################*/

    if(!text) return 0;
    STRUCT_CONFIG reader = {.cursor = text};
    int status;
    while((status = CONFIG_READER_NEXT(&reader, mpi)) > 0){
      for(int index=0; index<count; index++){
        if(strcmp(reader.key, names[index]) == 0
            && PARSE_ANGLE_DEGREES(reader.value, &values[index]) != 0){
          status = -1;
          break;
        }
      }
      if(status < 0) break;
    }
    free(reader.line);
    return status == 0 ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int CONFIG_OBSERVATION_ANGLE(const STRUCT_CONFIG_DOC *document,
    int view_index, STRUCT_VIEW_GEOMETRY *angle, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Apply view defaults followed by one view's observer-angle overrides.
      Input parameters:
        document, split control document.
        view_index, selected zero-based viewing direction.
      Output parameters:
        angle, validated observer longitude, latitude, and Stokes rotation.
      Return:
        0 on success; -1 for invalid view or geometry.
    ######################################################################*/

    if(!document || !angle || view_index < 0
        || view_index >= document->nviews) return -1;

    const char *names[3] = {"observer_longitude", "observer_latitude",
        "stokes_rotation"};

    double values[3] = {0.0, 0.0, 0.0};

    if(CONFIG_GEOMETRY_VALUES(document->view_defaults, names, values, 3, mpi)
        != 0 || CONFIG_GEOMETRY_VALUES(document->views[view_index], names,
        values, 3, mpi) != 0) return -1;

    return Observation_Angle_Set(angle, values[0], values[1], values[2]);
}

/*--------------------------------------------------------------------------------*/

static int CONFIG_DOCUMENT_LOAD(const char filename[],
    STRUCT_CONFIG_DOC *document, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read a control file once on world rank zero and broadcast its text.
      Input parameters:
        filename, path of the sectioned control file.
        mpi, MPI configuration.
      Output parameters:
        document, populated in-memory control document on every rank.
      Return:
        0 on success; -1 for file, allocation, MPI, or syntax failure.
      Note:
        Only world rank zero accesses the filesystem.  The complete text is
        released after splitting; the caller releases the section
        buffers with CONFIG_DOCUMENT_FREE().
    ######################################################################*/

    if(!filename || !document || !mpi) return -1;

    memset(document, 0, sizeof(*document));

    unsigned long long length = 0;
    int status = 0;
    char *text = NULL;

    if(mpi->world_rank == 0){
      FILE *file = fopen(filename, "rb");

      if(!file || fseek(file, 0, SEEK_END) != 0){
        status = -1;

      }else{
        long file_size = ftell(file);

        if(file_size < 0 || file_size > INT_MAX
            || fseek(file, 0, SEEK_SET) != 0){
          status = -1;
        }else{
          length = (unsigned long long)file_size;
          text = malloc((size_t)length+1);
          if(!text || fread(text, 1, (size_t)length,
              file) != (size_t)length) 
            status = -1;
        }
      }
      if(file && fclose(file) != 0) status = -1;
    }

    if(MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD) != MPI_SUCCESS
        || status != 0){
      free(text);
      return -1;
    }

    if(MPI_Bcast(&length, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD)
        != MPI_SUCCESS){
      free(text);
      return -1;
    }

    if(mpi->world_rank != 0){
      text = malloc((size_t)length+1);
      if(!text) status = -1;
    }

    if(MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN,
        MPI_COMM_WORLD) != MPI_SUCCESS || status != 0){
      free(text);
      return -1;
    }

    if(MPI_Bcast(text, (int)length, MPI_BYTE, 0, MPI_COMM_WORLD)
        != MPI_SUCCESS){
      free(text);
      return -1;
    }

    text[length] = '\0';
    status = CONFIG_DOCUMENT_SPLIT(document, text);
    
    free(text);
    if(status != 0) CONFIG_DOCUMENT_FREE(document);

    return status;
}

/*--------------------------------------------------------------------------------*/

static int GET_GLOBAL_KEYS(STRUCT_KEYS keywords[], STRUCT_INV_IO *input, 
    STRUCT_PARA *params, STRUCT_DREAM *dream, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Convert and validate global inversion and DREAM keywords.
      Input parameters:
        keywords, parsed global keyword values.
        mpi, MPI configuration used for reporting.
      Output parameters:
        input, shared paths and solution region.
        params, shared magnetic controls.
        dream, shared DREAM sampling controls.
      Return:
        0 on success; -1 for invalid configuration.
    ######################################################################*/

    const char *rname = "Get_Keys";

    INPUT_INT_RANGE(KEY_VERBOSE, mpi->verbose_level, 0, 4);
    if(mpi->verbose_level > 0){
      if(mpi->world_rank == 0){
        if(LOG_INIT(input->log_path) != 0){
          LOG_ERROR(ERR_LVL_ERROR, rname, "Cannot open the log file.");
        }
      }else if(mpi->verbose_level >= 4){
        char rank_log[Max_Line_Length+32];
        snprintf(rank_log, sizeof(rank_log), "%s.rank_%05d",
            input->log_path, mpi->world_rank);
        if(LOG_INIT(rank_log) != 0){
          LOG_ERROR(ERR_LVL_ERROR, rname, "Cannot open the rank log file.");
        }
      }
    }
    INPUT_VERBOSE("\n Verbose level: %d", mpi->verbose_level);
    

    STR_COPY(input->result_path, Max_Line_Length, 
        keywords[KEY_RESULT_PATH].line, 
        strlen(keywords[KEY_RESULT_PATH].line), true);
    STR_TRIM(input->result_path);
    STR_TRIM(keywords[KEY_RUN_MODE].line);
    if(strcasecmp(keywords[KEY_RUN_MODE].line, "INVERT") == 0){
      input->run_mode = RUN_INVERT;
    }else if(strcasecmp(keywords[KEY_RUN_MODE].line, "FORWARD") == 0){
      input->run_mode = RUN_FORWARD;
    }else{
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname,
          "run_mode must be INVERT or FORWARD.\n");
      return -1;
    }
    STR_COPY(input->synthetic_path, Max_Line_Length,
        keywords[KEY_SYNTHETIC_PATH].line,
        strlen(keywords[KEY_SYNTHETIC_PATH].line), true);
    STR_TRIM(input->synthetic_path);
    if(input->run_mode == RUN_FORWARD && !input->synthetic_path[0]){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname,
          "synthetic_path must be a nonempty file prefix.\n");
      return -1;
    }
    INPUT_VERBOSE("\n Result file path: %s", 
        input->result_path);

    STR_COPY(input->cache_path, Max_Line_Length, 
        keywords[KEY_CACHE_PATH].line, 
        strlen(keywords[KEY_CACHE_PATH].line), true);
    STR_TRIM(input->cache_path);
    INPUT_FLAG(KEY_USE_CACHE, input->use_cache, "Use inversion cache");

    STR_COPY(input->sample_path, Max_Line_Length, 
        keywords[KEY_SAMPLE_PATH].line, 
        strlen(keywords[KEY_SAMPLE_PATH].line), true);
    STR_TRIM(input->sample_path);

    if(input->run_mode == RUN_INVERT){
      INPUT_INT_RANGE(KEY_NCHAINS, dream->nchains, 11, 1000);
      INPUT_VERBOSE("\n Number of DREAM chains per island: %d",
          dream->nchains);

      INPUT_INT_RANGE(KEY_BURNIN_GENERATIONS, dream->burnin_generations,
          2, 1000000);
      INPUT_VERBOSE("\n Maximum number of burn-in generations: %d",
          dream->burnin_generations);

      INPUT_INT_RANGE(KEY_SAMPLING_GENERATIONS, dream->sampling_generations, 2,
          1000000);
      INPUT_VERBOSE("\n Number of sampling generations: %d",
          dream->sampling_generations);

      INPUT_INT_RANGE(KEY_MAX_PAIR, dream->max_pairs, 1, 1000000);
      INPUT_VERBOSE("\n Maximum number of chain pairs: %d", 
          dream->max_pairs);
      if(dream->nchains <= 2*dream->max_pairs){
        if(mpi->world_rank == 0){
          LOG_ERROR(ERR_LVL_ERROR, rname,
              "num_chains must be greater than 2*max_pair.\n");
        }
        return -1;
      }

      INPUT_INT_RANGE(KEY_NCR, dream->ncr, 1, MAX_MODEL_PARAMS);
      INPUT_VERBOSE("\n Number of crossover probabilities: %d", 
          dream->ncr);

      INPUT_FLAG(KEY_CR_UPDATE, dream->update_crossover, 
          "Update crossover probability");

      INPUT_FLAG(KEY_REPLACE_OUTLIER_CHAINS, dream->replace_outlier_chains,
          "Replace outlier chains during burn-in");

      STR_TRIM(keywords[KEY_OUTLIER_REPLACEMENT_GENERATIONS].line);
      if(keywords[KEY_OUTLIER_REPLACEMENT_GENERATIONS].line[0]){
        INPUT_INT_RANGE(KEY_OUTLIER_REPLACEMENT_GENERATIONS,
            dream->outlier_replacement_generations, 0, dream->burnin_generations);
      }else{
        dream->outlier_replacement_generations = dream->burnin_generations/2;
      }
      INPUT_VERBOSE("\n Outlier-chain replacement generation cutoff: %d",
          dream->outlier_replacement_generations);

      INPUT_FLAG(KEY_PROPOSAL_NOISE_UPDATE, dream->update_proposal_noise,
          "Update proposal noise scale");

      STR_TRIM(keywords[KEY_SAMPLE_OUTPUT].line);
      STR_TOUPPER(keywords[KEY_SAMPLE_OUTPUT].line);
      if(strcmp(keywords[KEY_SAMPLE_OUTPUT].line, "NONE") == 0){
        dream->sample_output = SAMPLE_OUTPUT_NONE;
      }else if(strcmp(keywords[KEY_SAMPLE_OUTPUT].line, "MAGNETIC") == 0){
        dream->sample_output = SAMPLE_OUTPUT_MAGNETIC;
      }else if(strcmp(keywords[KEY_SAMPLE_OUTPUT].line, "ALL") == 0){
        dream->sample_output = SAMPLE_OUTPUT_ALL;
      }else{
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "sample_output must be NONE, MAGNETIC, or ALL.\n");
        return -1;
      }
      INPUT_VERBOSE("\n Sample output: %s", 
          keywords[KEY_SAMPLE_OUTPUT].line);

      INPUT_INT_RANGE(KEY_ISLAND_SIZE, mpi->requested_island_size, 1, 
          1000000);
      INPUT_VERBOSE("\n MPI processes per island: %d", 
          mpi->requested_island_size);

    }

    int sol_box[4];
    if(!PARSE_INT_LIST(keywords[KEY_SOL_BOX].line, sol_box, 4)){
      if(mpi->world_rank==0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "sol_box requires four integers.\n");
      return -1;
    }
    input->sol_box[0][0] = sol_box[0];
    input->sol_box[0][1] = sol_box[1];
    input->sol_box[1][0] = sol_box[2];
    input->sol_box[1][1] = sol_box[3];
    INPUT_VERBOSE( 
        "\n Solution region\n X: %d to %d \n Y: %d to %d", 
        input->sol_box[0][0], input->sol_box[0][1], 
        input->sol_box[1][0], input->sol_box[1][1]);

    INPUT_INT_RANGE(KEY_VOIGT_PRECISION, input->voigt_precision, 1, 8);
    INPUT_VERBOSE("\n Voigt function accuracy: %d", input->voigt_precision);

    if(input->run_mode == RUN_INVERT){
      if(!PARSE_DOUBLE(keywords[KEY_DREAM_MEMORY].line, 
          &dream->max_memory_gb) || dream->max_memory_gb <= 0.0 
          || dream->max_memory_gb > 1024.0){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "max_dream_memory_gb must be in the range (0, 1024].\n");
        return -1;
      }
      INPUT_VERBOSE("\n DREAM memory limit per rank: %g GiB", 
          dream->max_memory_gb);
      if(!PARSE_DOUBLE(keywords[KEY_SAMPLE_FILE_LIMIT].line,
          &dream->max_sample_file_gb) || dream->max_sample_file_gb <= 0.0
          || dream->max_sample_file_gb > 1048576.0){
        if(mpi->world_rank == 0){
          LOG_ERROR(ERR_LVL_ERROR, rname,
              "max_sample_file_gb must be in the range (0, 1048576].\n");
        }
        return -1;
      }
      INPUT_VERBOSE("\n Sample file size limit: %g GiB",
          dream->max_sample_file_gb);
    }

    PAR_BOUNDS(KEY_BZ_LIMIT, 0, "Bz", "[G]");
    PAR_BOUNDS(KEY_BX_LIMIT, 1, "Bx", "[G]");
    PAR_BOUNDS(KEY_BY_LIMIT, 2, "By", "[G]");
    PAR_INVERSION(KEY_INV_BZ, 0, "Bz");
    PAR_INVERSION(KEY_INV_BX, 1, "Bx");
    PAR_INVERSION(KEY_INV_BY, 2, "By");
    
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int GET_VIEW_KEYS(STRUCT_KEYS keywords[], STRUCT_VIEW_INPUT *view_input, 
    STRUCT_PARA *params, STRUCT_STK *stokes, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Convert and validate one view's spectral and atmospheric keywords.
      Input parameters:
        keywords, parsed view keyword values.
        mpi, MPI configuration used for reporting.
      Output parameters:
        view_input, observed FITS and wavelength paths.
        params, view-specific model controls.
        stokes, view-specific profile and noise controls.
      Return:
        0 on success; -1 for invalid configuration.
    ######################################################################*/

    const char *rname = "GET_VIEW_KEYS";

    for(int i=0; i<params->nlines; i++){
      INPUT_VERBOSE("\n Line center: %e, Effective lande factor: %e", 
          params->lines[i].wavelength0, params->lines[i].lande_factor);
    }

    STR_COPY(view_input->data_path, Max_Line_Length, 
      keywords[KEY_DATA_PATH].line, 
      strlen(keywords[KEY_DATA_PATH].line), true);
    STR_TRIM(view_input->data_path);
    INPUT_VERBOSE("\n Data file path: %s", 
        view_input->data_path);
    if(!FILE_EXIST(view_input->data_path) && mpi->world_rank==0){
      LOG_ERROR(ERR_LVL_ERROR, rname, "Data file does not exist.\n");
    }

    STR_COPY(view_input->wavelength_path, Max_Line_Length, 
        keywords[KEY_WAV_PATH].line, 
        strlen(keywords[KEY_WAV_PATH].line), true);
    STR_TRIM(view_input->wavelength_path);
    INPUT_VERBOSE("\n Wavelength file path: %s", 
        view_input->wavelength_path);
    if(!FILE_EXIST(view_input->wavelength_path) && mpi->world_rank==0){
      LOG_ERROR(ERR_LVL_ERROR, rname, 
          "Wavelength file does not exist.\n");
    }
    
    STR_TRIM(keywords[KEY_NOISE_MODE].line);
    STR_TOUPPER(keywords[KEY_NOISE_MODE].line);
    if(strcmp(keywords[KEY_NOISE_MODE].line, "INTENSITY1") == 0){
      stokes->noise_mode = NOISE_FROM_INTENSITY1;
    }else if(strcmp(keywords[KEY_NOISE_MODE].line, "INTENSITY2") == 0){
      stokes->noise_mode = NOISE_FROM_INTENSITY2;
    }else if(strcmp(keywords[KEY_NOISE_MODE].line, "INTENSITY3") == 0){
      stokes->noise_mode = NOISE_FROM_INTENSITY3;
    }else if(strcmp(keywords[KEY_NOISE_MODE].line, "PIXEL") == 0){
      stokes->noise_mode = NOISE_PER_PIXEL;
    }else if(strcmp(keywords[KEY_NOISE_MODE].line, "GLOBAL") == 0){
      stokes->noise_mode = NOISE_GLOBAL;
    }else{
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "noise_mode must be INTENSITY1, INTENSITY2, INTENSITY3, "
          "PIXEL, or GLOBAL.\n");
      return -1;
    }
    if(stokes->noise_mode <= NOISE_FROM_INTENSITY3){
      bool noise_values_valid = PARSE_DOUBLE_LIST(
          keywords[KEY_NOISE_LEVEL].line, stokes->noise_level, 4);
      if(!noise_values_valid){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "noise_level requires four finite numeric values for I, Q, U, V.\n");
        return -1;
      }
      for(int istk=0; istk<4; istk++){
        if(stokes->noise_level[istk] <= 0.0){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname,
              "noise_level values must be positive.\n");
          return -1;
        }
      }
    }
    INPUT_VERBOSE("\n Noise mode: %s", 
        keywords[KEY_NOISE_MODE].line);
    if(!PARSE_DOUBLE(keywords[KEY_REGION_GAP].line, 
        &stokes->region_gap) || stokes->region_gap <= 0.0){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "region_gap must be a finite positive wavelength interval.\n");
      return -1;
    }
    INPUT_VERBOSE("\n Spectral region gap [Angstrom]: %g", 
        stokes->region_gap);
    if(!PARSE_DOUBLE(keywords[KEY_LINE_WINGS].line, 
        &stokes->line_wing_widths) || stokes->line_wing_widths <= 0.0 
        || stokes->line_wing_widths > 10000.0){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "line_wing_widths must be in the range (0, 10000].\n");
      return -1;
    }
    INPUT_VERBOSE("\n Line-wing cutoff: %g Doppler widths", 
        stokes->line_wing_widths);
    
    PAR_BOUNDS(KEY_VLOS_LIMIT, 3, "Vlos", "[km/s]");
    PAR_BOUNDS(KEY_DOPPLER_LIMIT, 4, "Doppler width", "[mA]");
    PAR_BOUNDS(KEY_DAMPING_LIMIT, 5, "Damping width", "[Dopp]");
    PAR_BOUNDS(KEY_ETA_LIMIT, 6, "Eta", "");
    PAR_BOUNDS(KEY_BETA_LIMIT, 8, "Beta", "");

    PAR_INVERSION(KEY_INV_VLOS, 3, "Vlos");
    PAR_INVERSION(KEY_INV_DOPPLER, 4, "Doppler width");
    PAR_INVERSION(KEY_INV_DAMPING, 5, "Damping width");
    PAR_INVERSION(KEY_INV_ETA, 6, "Eta");
    PAR_INVERSION(KEY_INV_CONT, 7, "Continuum");
    PAR_INVERSION(KEY_INV_BETA, 8, "Beta");

    for(int imodel=0; imodel<9; imodel++){
      if(imodel == 7) continue;
      if(!isfinite(params->limits[imodel][0]) 
          || !isfinite(params->limits[imodel][1]) 
          || params->limits[imodel][0] > params->limits[imodel][1]){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "parameter bounds must be finite and ordered.\n");
        return -1;
      }
      if(!params->inv[imodel] && !isfinite(params->value_const[imodel])){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "fixed parameter values must be finite.\n");
        return -1;
      }
    }

    if(params->limits[4][0] <= 0.0 || params->limits[5][0] < 0.0 
        || params->limits[6][0] < 0.0 || params->limits[8][0] < 0.0 
        || params->limits[8][1] > 1.0){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "physical bounds require Dopp>0, Damp>=0, Eta>=0 " 
          "and 0<=Beta<=1.\n");
      return -1;
    }

    if((!params->inv[4] && params->value_const[4] <= 0.0) 
        || (!params->inv[5] && params->value_const[5] < 0.0) 
        || (!params->inv[6] && params->value_const[6] < 0.0) 
        || (!params->inv[8] && (params->value_const[8] < 0.0 
        || params->value_const[8] > 1.0))){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "fixed values require Dopp>0, Damp>=0, Eta>=0 " 
          "and 0<=Beta<=1.\n");
      return -1;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

static int READ_VIEW_SPECIAL(const char *key, const char *value,
    STRUCT_KEYS keywords[], STRUCT_PARA *params, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Parse spectral lines and indexed per-line or per-region overrides.
      Input parameters:
        key, keyword name.
        value, keyword value.
        mpi, MPI configuration used for reporting.
      Input/output parameters:
        keywords, line-presence flag when a line is parsed.
        params, selected view's model parameters.
      Return:
        1 when handled; 0 when not special; -1 for invalid input.
    ######################################################################*/

    const char *rname = "READ_VIEW_SPECIAL";

    if(strcmp(key, "observer_longitude") == 0
        || strcmp(key, "observer_latitude") == 0
        || strcmp(key, "stokes_rotation") == 0) return 1;

    if(strcmp(key, keywords[KEY_LINES].keyword) == 0){
      if(params->nlines >= NUM_LINES){
        if(mpi->world_rank == 0){
          snprintf(message_buffer, sizeof(message_buffer),
              "\nKeyword %s may be specified at most %d times.\n",
              key, NUM_LINES);
          LOG_ERROR(ERR_LVL_ERROR, rname, message_buffer);
        }

      }else{
        STRUCT_MELINE *line = &params->lines[params->nlines];
        double line_values[2];
        if(!PARSE_DOUBLE_LIST(value, line_values, 2)){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname,
              "Invalid spectral-line wavelength or Lande factor.\n");
          return -1;
        }

        line->wavelength0 = line_values[0];
        line->lande_factor = line_values[1];

        line->zeeman_shift = 4.6686e-10*line->lande_factor
            *line->wavelength0*line->wavelength0;
            
        params->nlines++;
        keywords[KEY_LINES].set = true;
      }
      return 1;
    }

    bool found = false;
    static const char *line_bounds[3] = {
        "Bounds_Dopp_", "Bounds_Damp_", "Bounds_Eta_"};

    static const char *line_invert[3] = {
        "Invert_Dopp_", "Invert_Damp_", "Invert_Eta_"};

    static const char *region_bounds = "Bounds_Beta_";

    static const char *region_invert[2] = {
        "Invert_Continuum_", "Invert_Beta_"};

    int item_id = -1;
    if(INDEXED_KEY(key, "Bounds_Continuum_", &item_id)){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_WARNING, rname, 
          "Bounds_Continuum_<region> is not supported because continuum " 
          "bounds are derived from each observed profile.\n");
      return -1;
    }

    for(int itype=0; itype<3 && !found; itype++){
      if(INDEXED_KEY(key, line_bounds[itype], &item_id)){
        if(item_id < 0 || item_id >= NUM_LINES 
            || !PARSE_DOUBLE_LIST(value,
              params->lines[item_id].custom_limits[itype], 2)){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
              "invalid indexed line-parameter bounds.\n");
          return -1;
        }
        params->lines[item_id].custom_bounds[itype] = true;
        found = true;

      }else if(INDEXED_KEY(key, line_invert[itype], &item_id)){
        if(item_id < 0 || item_id >= NUM_LINES 
            || INVERSION_VALUE(value, 
              &params->lines[item_id].custom_inv[itype], 
              &params->lines[item_id].custom_value[itype]) != 0){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
              "invalid indexed line inversion control.\n");
          return -1;
        }

        params->lines[item_id].custom_inversion[itype] = true;
        found = true;
      }
    }

    if(!found && INDEXED_KEY(key, region_bounds, &item_id)){
      const int itype = 1;
      if(item_id < 0 || item_id >= NUM_REGIONS 
          || !PARSE_DOUBLE_LIST(value,
            params->regions[item_id].custom_limits[itype], 2)){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "invalid indexed region-parameter bounds.\n");
        return -1;
      }
      params->regions[item_id].custom_bounds[itype] = true;
      found = true;
    }

    for(int itype=0; itype<2 && !found; itype++){
      if(INDEXED_KEY(key, region_invert[itype], &item_id)){
        if(item_id < 0 || item_id >= NUM_REGIONS 
            || INVERSION_VALUE(value, 
              &params->regions[item_id].custom_inv[itype], 
              &params->regions[item_id].custom_value[itype]) != 0){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
              "invalid indexed region inversion control.\n");
          return -1;
        }

        params->regions[item_id].custom_inversion[itype] = true;
        found = true;
      }
    }

    if(found) return 1;

    return 0;
}

/*--------------------------------------------------------------------------------*/

static int STORE_KEYWORD(const STRUCT_CONFIG *reader,
    STRUCT_KEYS keywords[], const STRUCT_KEYS other_keywords[],
    STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Store a regular keyword or report an unknown or misplaced keyword.
      Input parameters:
        reader, current key and value.
        other_keywords, keyword table belonging to the other scope.
        mpi, MPI configuration used for reporting.
      Input/output parameters:
        keywords, accepted keyword table and parsed values.
      Return:
        0 on success; -1 for a keyword in the wrong scope.
    ######################################################################*/

    for(int i=0; i<KEY_TOTAL; i++){
      if(!keywords[i].keyword[0]
          || strcmp(reader->key, keywords[i].keyword) != 0) continue;

      if(keywords[i].set && mpi->world_rank == 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "\nKeyword %s is redefined; using the last value.\n",
            reader->key);
        LOG_ERROR(ERR_LVL_WARNING, "STORE_KEYWORD", message_buffer);
      }

      STR_COPY(keywords[i].line, Max_Line_Length, reader->value,
          reader->value_length, true);

      keywords[i].set = true;
      return 0;
    }

    for(int i=0; i<KEY_TOTAL; i++){
      if(!other_keywords[i].keyword[0]
          || strcmp(reader->key, other_keywords[i].keyword) != 0) continue;

      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, "STORE_KEYWORD",
          "keyword is placed in the wrong configuration scope.\n");

      return -1;
    }

    if(mpi->world_rank == 0){
      snprintf(message_buffer, sizeof(message_buffer),
          "\n Unknown keyword: %s\n", reader->key);
      LOG_ERROR(ERR_LVL_WARNING, "STORE_KEYWORD", message_buffer);
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

static int CHECK_REQUIRED_KEYWORDS(const STRUCT_KEYS keywords[],
    STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Report required keywords missing after all sections are scanned.
      Input parameters:
        keywords, completed keyword table.
        mpi, MPI configuration used for reporting.
      Return:
        0 when all required keywords are present; -1 otherwise.
    ######################################################################*/

    int missing_required = 0;

    for(int i=0; i<KEY_TOTAL; i++){
      if(keywords[i].required && !keywords[i].set){
        missing_required++;
        if(mpi->world_rank == 0){
          snprintf(message_buffer, sizeof(message_buffer),
              "\nRequired keyword is missing: %.64s\n",
              keywords[i].keyword);
          LOG_ERROR(ERR_LVL_ERROR, "CHECK_REQUIRED_KEYWORDS", message_buffer);
        }
      }
    }

    return missing_required == 0 ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int READ_SECTION(const char *text, STRUCT_KEYS keywords[],
    STRUCT_PARA *params, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read regular keywords and optional view-specific indexed controls.
      Input parameters:
        text, null-terminated configuration section.
        params, view model, or NULL for global scope.
        mpi, rank and diagnostic controls.
      Input/output parameters:
        keywords, values and presence flags updated by this section.
      Return:
        0 on success; -1 on a parsing or scope error.
    ######################################################################*/

    STRUCT_CONFIG reader = {.cursor = text};
    int status;
    while((status = CONFIG_READER_NEXT(&reader, mpi)) > 0){
      int handled = params ? READ_VIEW_SPECIAL(reader.key, reader.value,
          keywords, params, mpi) : 0;
      if(handled < 0 || (handled == 0
          && STORE_KEYWORD(&reader, keywords,
              params ? GLOBAL_KEYWORDS : VIEW_KEYWORDS, mpi) != 0)){
        status = -1;
        break;
      }
    }
    free(reader.line);
    return status == 0 ? 0 : -1;
}

/*--------------------------------------------------------------------------------*/

static int RDINPUT_GLOBAL_MEMORY(const char text[], STRUCT_INV_IO *input, 
    STRUCT_PARA *params, STRUCT_DREAM *dream, STRUCT_MPI *mpi,
    STRUCT_TARGET_POSITION *target, const STRUCT_VIEW_GEOMETRY *reference){

    /*######################################################################
      Purpose:
        Parse global inversion, DREAM, and magnetic-field frame controls.
      Input parameters:
        text, global key-value block.
        mpi, MPI configuration used for reporting.
        reference, resolved view 0 angles used when the field-frame group
          is incomplete; all three angles are replaced together.
      Output parameters:
        input, shared inversion I/O controls.
        params, shared magnetic controls.
        dream, shared DREAM sampling controls.
        target, validated +z direction of the shared magnetic-field frame.
      Return:
        0 on success; -1 for invalid configuration.
    ######################################################################*/

    if(!text || !input || !params || !dream || !mpi || !target || !reference)
      return -1;

    STRUCT_KEYS keywords[KEY_TOTAL];

    memcpy(keywords, GLOBAL_KEYWORDS, sizeof(keywords));
    
    snprintf(input->log_path, sizeof(input->log_path), "./log_%05d",
        mpi->world_rank);

    mpi->verbose_level = 0;
    params->nlines = 0;
    params->nregions = 0;

    if(READ_SECTION(text, keywords, NULL, mpi) != 0
        || CHECK_REQUIRED_KEYWORDS(keywords, mpi) != 0){ 
      return -1;
    }

    double longitude = reference->longitude, latitude = reference->latitude;
    double rotation = reference->stokes_rotation;
    bool complete = keywords[KEY_FIELD_FRAME_LONGITUDE].set
        && keywords[KEY_FIELD_FRAME_LATITUDE].set
        && keywords[KEY_FIELD_FRAME_ROTATION].set;
    bool any = keywords[KEY_FIELD_FRAME_LONGITUDE].set
        || keywords[KEY_FIELD_FRAME_LATITUDE].set
        || keywords[KEY_FIELD_FRAME_ROTATION].set;

    if(complete && (PARSE_ANGLE_DEGREES(
        keywords[KEY_FIELD_FRAME_LONGITUDE].line, &longitude) != 0
        || PARSE_ANGLE_DEGREES(keywords[KEY_FIELD_FRAME_LATITUDE].line,
        &latitude) != 0 || PARSE_ANGLE_DEGREES(
        keywords[KEY_FIELD_FRAME_ROTATION].line, &rotation) != 0)){

      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, 
          "RDINPUT_GLOBAL_MEMORY",
          "invalid field_frame longitude, latitude, or rotation.\n");

      return -1;
    }

    if(Target_Position_Set(target, longitude, latitude, rotation,
        !complete) != 0){
      return -1;
    }

    if(!complete && any && mpi->world_rank == 0){
      LOG_ERROR(ERR_LVL_WARNING, "RDINPUT_GLOBAL_MEMORY",
          "incomplete field_frame config ignored; all axes use view 0.\n");
    }

    return GET_GLOBAL_KEYS(keywords, input, params, dream, mpi);
}

/*--------------------------------------------------------------------------------*/

static int RDINPUT_VIEW_MEMORY(const char defaults[], const char text[],
    STRUCT_VIEW_INPUT *view_input, STRUCT_PARA *params, STRUCT_STK *stokes, 
    STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Apply view defaults and one view's spectral and atmospheric controls.
      Input parameters:
        defaults, optional view-default key-value block.
        text, selected view key-value block.
        mpi, MPI configuration used for reporting.
      Output parameters:
        view_input, observed FITS and wavelength paths.
        params, view-specific model and spectral-line controls.
        stokes, view-specific profile and noise controls.
      Return:
        0 on success; -1 for invalid configuration.
    ######################################################################*/

    const char *rname = "RDINPUT_VIEW_MEMORY";

    STRUCT_KEYS keywords[KEY_TOTAL];
    memcpy(keywords, VIEW_KEYWORDS, sizeof(keywords));

    params->nlines = 0;
    params->nregions = 0;
    params->lines = calloc(NUM_LINES, sizeof(*params->lines));
    params->regions = calloc(NUM_REGIONS, sizeof(*params->regions));

    if(!params->lines || !params->regions) return -1;

    if((defaults && READ_SECTION(defaults, keywords, params, mpi) != 0)
        || READ_SECTION(text, keywords, params, mpi) != 0
        || CHECK_REQUIRED_KEYWORDS(keywords, mpi) != 0) return -1;

    for(int iline=params->nlines; iline<NUM_LINES; iline++){
      for(int itype=0; itype<3; itype++){
        if(params->lines[iline].custom_bounds[itype] 
            || params->lines[iline].custom_inversion[itype]){
          if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
              "indexed line parameter refers to an undefined line.\n");
          return -1;
        }
      }
    }

    if(params->nlines < 1){
      if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
          "At least one spectral line is required.\n");
      return -1;
    }

    for(int iline=0; iline<params->nlines; iline++){

      STRUCT_MELINE *line = &params->lines[iline];

      if(!isfinite(line->wavelength0) || line->wavelength0 <= 0.0 
          || !isfinite(line->lande_factor)){

        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, rname, 
            "line wavelength must be positive and line values finite.\n");

        return -1;
      }
    }
  
    return GET_VIEW_KEYS(keywords, view_input, params, stokes, mpi);
}

/*--------------------------------------------------------------------------------*/

static int RDINPUT_GLOBAL(const STRUCT_CONFIG_DOC *document,
    STRUCT_MULTIVIEW *multiview, STRUCT_DREAM *dream, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read shared controls once and allocate the multi-view arrays.
      Input parameters:
        document, validated in-memory control document.
        mpi, MPI configuration used for reporting and validation.
      Output parameters:
        multiview, allocated arrays and shared configuration.
        dream, shared DREAM controls populated exactly once.
      Return:
        0 on success; -1 for invalid input, allocation, or configuration.
    ######################################################################*/

    if(!document || document->nviews < 1 || !multiview || !dream || !mpi)
        return -1;

    multiview->nviews = document->nviews;
    
    const size_t count = (size_t)multiview->nviews;

    multiview->view_input = calloc(count, sizeof(*multiview->view_input));
    multiview->stokes = calloc(count, sizeof(*multiview->stokes));
    multiview->view_params = calloc(count, sizeof(*multiview->view_params));
    multiview->views = calloc(count, sizeof(*multiview->views));

    if(!multiview->view_input || !multiview->stokes || !multiview->view_params
        || !multiview->views){
      FREE_MULTIVIEW_CONFIG(multiview);
      return -1;
    }

    STRUCT_VIEW_GEOMETRY reference;
    if(CONFIG_OBSERVATION_ANGLE(document, 0, &reference, mpi) != 0){
      FREE_MULTIVIEW_CONFIG(multiview);
      return -1;
    }

    int status = RDINPUT_GLOBAL_MEMORY(
        document->global ? document->global : "",
        &multiview->inversion_io, &multiview->view_params[0], dream, mpi,
        &multiview->target, &reference);

    if(status == 0){
      for(int iview=0; iview<multiview->nviews; iview++){
        multiview->stokes[iview].faddeeva.precision_digits
            = multiview->inversion_io.voigt_precision;
      }
    }

    if(status != 0){ 
      FREE_MULTIVIEW_CONFIG(multiview); 
      return -1; 
    }
    
    return 0;
}

/*--------------------------------------------------------------------------------*/

static int RDINPUT_VIEW(const STRUCT_CONFIG_DOC *document, int view_index, 
    STRUCT_MULTIVIEW *multiview, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read one independent viewing-direction section without modifying the
        shared DREAM controls.
      Input parameters:
        document, validated in-memory control document.
        view_index, zero-based [view n] section to parse.
        multiview, storage previously allocated by RDINPUT_GLOBAL.
        mpi, MPI configuration used for reporting and validation.
      Output parameters:
        multiview, with the selected view configuration populated.
      Return:
        0 on success; -1 for an invalid index, configuration, or angle.
    ######################################################################*/

    if(!document || !multiview || !mpi || view_index < 0
        || view_index >= multiview->nviews || !multiview->view_input
        || !multiview->stokes || !multiview->view_params || !multiview->views){
      return -1;
    }

    STRUCT_VIEW_GEOMETRY angle;

    if(view_index > 0){
      for(int index=0; index<3; index++){
        memcpy(multiview->view_params[view_index].limits[index],
            multiview->view_params[0].limits[index],
            sizeof(multiview->view_params[view_index].limits[index]));
        multiview->view_params[view_index].inv[index]
            = multiview->view_params[0].inv[index];
        multiview->view_params[view_index].value_const[index]
            = multiview->view_params[0].value_const[index];
      }
    }

    int status = CONFIG_OBSERVATION_ANGLE(document, view_index, &angle, mpi);

    if(status == 0) status = RDINPUT_VIEW_MEMORY(document->view_defaults,
        document->views[view_index] ? document->views[view_index] : "",
        &multiview->view_input[view_index],
        &multiview->view_params[view_index],
        &multiview->stokes[view_index], mpi);

    if(status != 0) return -1;

    multiview->views[view_index].stokes = &multiview->stokes[view_index];
    multiview->views[view_index].params = &multiview->view_params[view_index];
    multiview->stokes[view_index].target_basis = &multiview->target_basis;

    Frame_Basis_Set(angle.longitude, angle.latitude, angle.stokes_rotation,
        multiview->stokes[view_index].view_z,
        multiview->stokes[view_index].view_x,
        multiview->stokes[view_index].view_y);
    multiview->views[view_index].observation_angle = angle;

    if(view_index == 0){
      if(multiview->target.use_view0){
        memcpy(multiview->target_basis.target_z, multiview->stokes[0].view_z,
            sizeof(multiview->target_basis.target_z));
        memcpy(multiview->target_basis.target_x, multiview->stokes[0].view_x,
            sizeof(multiview->target_basis.target_x));
        memcpy(multiview->target_basis.target_y, multiview->stokes[0].view_y,
            sizeof(multiview->target_basis.target_y));
      }else{
        Frame_Basis_Set(multiview->target.longitude, multiview->target.latitude,
            multiview->target.rotation, multiview->target_basis.target_z,
            multiview->target_basis.target_x, multiview->target_basis.target_y);
      }
    }

    Field_Transform_Init(&multiview->stokes[view_index]);
    return 0;
}

/*--------------------------------------------------------------------------------*/

int Model_Layout_Init(STRUCT_PARA *params, STRUCT_STK *stokes, STRUCT_MPI *mpi){

  /*######################################################################
    Purpose:
      Construct and validate the complete multi-line model layout.
    Input parameters:
      params, parsed parameter defaults and spectral-line definitions.
      stokes, observed wavelength grid and region controls.
      mpi, MPI rank information used for reporting errors.
    Output parameters:
      params, finalized model, line, and region parameter mappings.
    Return:
      0 on success; -1 when region construction or validation fails.
  ######################################################################*/

  int region_status = SPECTRAL_REGIONS_INIT(params, stokes);

  if(region_status != 0){
    if(mpi->world_rank == 0){
      if(region_status == -2){
        snprintf(message_buffer, sizeof(message_buffer), 
            "region_gap=%g Angstrom produces %d regions; the maximum is " 
            "%d. Increase region_gap or NUM_REGIONS.\n", 
            stokes->region_gap, params->nregions, NUM_REGIONS);
        LOG_ERROR(ERR_LVL_ERROR, "Model_Layout_Init", message_buffer);
      }else{
        LOG_ERROR(ERR_LVL_ERROR, "Model_Layout_Init", 
            "failed to split the wavelength grid into spectral regions.\n");
      }
    }
    return -1;
  }

  for(int iregion=params->nregions; iregion<NUM_REGIONS; iregion++){
    for(int itype=0; itype<2; itype++){
      if(params->regions[iregion].custom_bounds[itype] 
          || params->regions[iregion].custom_inversion[itype]){
        if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, "Model_Layout_Init", 
            "indexed region parameter refers to an undefined region.\n");
        return -1;
      }
    }
  }

  if(PARAMETER_LAYOUT_INIT(params) != 0 
      || MODEL_LAYOUT_VALIDATE(params) != 0){
    if(mpi->world_rank == 0) LOG_ERROR(ERR_LVL_ERROR, "Model_Layout_Init", 
        "failed to build spectral regions or dynamic model parameters.\n");
    return -1;
  }

  return 0;
}

/*--------------------------------------------------------------------------------*/

int RDINPUT_MULTIVIEW(const char filename[], STRUCT_MULTIVIEW *multiview,
    STRUCT_DREAM *dream, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read a complete sectioned multi-view control file.
      Input parameters:
        filename, path of the multi-view control file.
        mpi, MPI configuration used for reporting and validation.
      Output parameters:
        multiview, fully populated view-specific configurations.
        dream, shared DREAM controls populated once.
      Return:
        0 on success; -1 when global or view-specific parsing fails.
      Note:
        The control file is read once on world rank zero, broadcast to all
        ranks, and subsequently parsed only from memory.
    ######################################################################*/

    STRUCT_CONFIG_DOC document = {0};

    if(CONFIG_DOCUMENT_LOAD(filename, &document, mpi) != 0) return -1;

    if(RDINPUT_GLOBAL(&document, multiview, dream, mpi) != 0){
      CONFIG_DOCUMENT_FREE(&document);
      return -1;
    }

    for(int iview=0; iview<multiview->nviews; iview++){
      if(RDINPUT_VIEW(&document, iview, multiview, mpi) != 0){
        CONFIG_DOCUMENT_FREE(&document);
        FREE_MULTIVIEW_CONFIG(multiview);
        return -1;
      }
    }

    CONFIG_DOCUMENT_FREE(&document);
    return 0;
}

/*--------------------------------------------------------------------------------*/

void FREE_MULTIVIEW_CONFIG(STRUCT_MULTIVIEW *multiview){

    /*######################################################################
      Purpose:
        Release all configuration and runtime storage owned by a multi-view
        data structure.
      Input/output parameters:
        multiview, structure to release and reset to zero.
    ######################################################################*/

    if(!multiview) return;

    for(int iview=0; iview<multiview->nviews; iview++){

      STRUCT_PARA *params = multiview->view_params
          ? &multiview->view_params[iview] : NULL;
      STRUCT_STK *stokes = multiview->stokes ? &multiview->stokes[iview] : NULL;

      if(params){
        if(params->bounds){ free(params->bounds[0]); free(params->bounds); }
        free(params->proposal_scale);
        free(params->narrower_guess);
        free(params->free_index);
        free(params->lines);
        free(params->regions);
      }

      if(stokes){
        free(stokes->wavelength);
        free(stokes->profile);
        free(stokes->synthetic);
        free(stokes->inv_noise);
        free(stokes->noise);
        free(stokes->faddeeva.exp_a2n2);
      }
    }

    STRUCT_PARA *joint = &multiview->joint_params;
    if(joint->bounds){ free(joint->bounds[0]); free(joint->bounds); }
    free(joint->proposal_scale);
    free(joint->narrower_guess);
    free(joint->free_index);

    free(multiview->inversion_io.result_buffer);
    free(multiview->inversion_io.error_buffer);
    free(multiview->inversion_io.cache);
    free(multiview->view_input);
    free(multiview->stokes);
    free(multiview->view_params);
    free(multiview->views);
    free(multiview->model_offset);
    memset(multiview, 0, sizeof(*multiview));
}

/*--------------------------------------------------------------------------------*/
