
#include "logger.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        Process-local logging, checked file lifecycle management, and safe
        fatal-error termination for the MPI runtime.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

static FILE *log_file = NULL;
static bool log_write_error_reported = false;
static bool console_enabled = true;
static char buffer[MAX_BUFFER_SIZE];
char message_buffer[MAX_MESSAGE_LENGTH];

/*--------------------------------------------------------------------------------*/

_Noreturn void ABORTED(void){

    /*######################################################################
      Purpose:
        Terminate the MPI job after a fatal error.
      Input parameters:
        None.
    ######################################################################*/

    fflush(NULL);

    int initialized = 0;
    int finalized = 0;
    
    if(MPI_Initialized(&initialized) == MPI_SUCCESS && initialized
        && MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized){
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    exit(EXIT_FAILURE);
}

/*--------------------------------------------------------------------------------*/

int LOG_INIT(const char *filename){

    /*######################################################################
      Purpose:
        Open the process log once for appending.
      Input parameters:
        filename, non-empty path of the log file.
      Return:
        0 on success; -1 for an invalid path, an already active log,
        or an open failure. Close explicitly with LOG_FINALIZE.
    ######################################################################*/

    if(!filename || !filename[0] || log_file) return -1;
    log_file = fopen(filename, "a");
    if(!log_file) return -1;
    log_write_error_reported = false;
    
    return 0;
}

/*--------------------------------------------------------------------------------*/

void LOG_SET_CONSOLE(bool enabled){

    /*######################################################################
      Purpose:
        Enable or suppress terminal output for the current process.
      Input parameters:
        enabled, true when LOG_WRITE may write to stderr.
    ######################################################################*/

    console_enabled = enabled;
}

/*--------------------------------------------------------------------------------*/

int LOG_FINALIZE(void){

    /*######################################################################
      Purpose:
        Close the active log file.
      Input parameters:
        None.
      Return:
        0 on success; EOF if closing (including flushing) the file fails.
    ######################################################################*/

    if(!log_file) return 0;

    FILE *file = log_file;
    log_file = NULL;

    return fclose(file);
}

/*--------------------------------------------------------------------------------*/

int LOG_FLUSH(void){

    /*######################################################################
      Purpose:
        Flush buffered file logs at a diagnostic or progress boundary.
      Return:
        0 on success or with no active file; EOF on a flush failure.
    ######################################################################*/

    return log_file ? fflush(log_file) : 0;
}

/*--------------------------------------------------------------------------------*/

static int LOG_WRITE_LINE(FILE *file, const char *msg, size_t length){

    /*######################################################################
      Purpose:
        Write one message and append a newline using stream buffering.
      Input parameters:
        file, open output stream owned by the caller.
        msg, message buffer containing at least length bytes.
        length, number of message bytes to write.
      Return:
        0 on success; -1 for a short write or newline failure.
    ######################################################################*/

    if(fwrite(msg, 1, length, file) != length || fputc('\n', file) == EOF){
      return -1;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

int LOG_WRITE(const char *msg, bool to_screen, bool verbose_flag){

    /*######################################################################
      Purpose:
        Write a message to the requested logging destinations.
      Input parameters:
        msg, the log message.
        to_screen, whether to also write the message to stderr.
        verbose_flag, whether this message is enabled.
      Return:
        0 on success or when disabled; -1 for an invalid message or a write
        failure.
    ######################################################################*/

    if(!verbose_flag) return 0;
    if(!msg) return -1;

    size_t length = strlen(msg);
    while(length > 0 && (msg[length-1] == '\n' || msg[length-1] == '\r')){
      length--;
    }

    int status = 0;
    if(to_screen && console_enabled
        && LOG_WRITE_LINE(stderr, msg, length) != 0) status = -1;

    if(log_file && LOG_WRITE_LINE(log_file, msg, length) != 0){
      status = -1;
      if(!log_write_error_reported){
        static const char warning[] =
            "-WARNING in routine LOG_WRITE: Failed to write the log file.";
        if(console_enabled){
          LOG_WRITE_LINE(stderr, warning, sizeof(warning)-1);
        }
        log_write_error_reported = true;
      }
    }

    return status;
}

/*--------------------------------------------------------------------------------*/

void LOG_ERROR(ERR_LVL lvl, const char *rname, const char *msg){

    /*######################################################################
      Purpose:
        Format and report a warning or fatal error.
      Input parameters:
        lvl, error severity.
        rname, function name.
        msg, the log message.
    ######################################################################*/

    const char *safe_rname = rname ? rname : "unknown";
    const char *safe_msg = msg ? msg : "no error message";
    int length = snprintf(buffer, sizeof(buffer), "%s in routine %s: %s",
        lvl == ERR_LVL_ERROR ? "-ERROR" : "-WARNING", safe_rname, safe_msg);

    if(length < 0){
      memcpy(buffer, "-ERROR: failed to format log message",
          sizeof("-ERROR: failed to format log message"));
    }else if((size_t)length >= sizeof(buffer)){
      static const char suffix[] = "... [truncated]";
      memcpy(buffer+sizeof(buffer)-sizeof(suffix), suffix, sizeof(suffix));
    }

    if(lvl == ERR_LVL_ERROR && !console_enabled){
      LOG_WRITE_LINE(stderr, buffer, strlen(buffer));
    }

    LOG_WRITE(buffer, true, true);
    if(LOG_FLUSH() != 0){
      fputs("-WARNING: Failed to flush the log file.\n", stderr);
    }

    fflush(stderr);

    if(lvl==ERR_LVL_ERROR) ABORTED();

    return;
}

/*--------------------------------------------------------------------------------*/

bool FILE_EXIST(const char *filename){

    /*######################################################################
      Purpose:
        Check whether a file can be opened for reading.
      Input parameters:
        filename, path of the file.
      Return:
        true when the file is readable; otherwise false.
    ######################################################################*/

    if(!filename || !filename[0]) return false;

    FILE *file = fopen(filename, "r");
    
    if(file){
      fclose(file);
      return true;
    }
    return false;
}

/*--------------------------------------------------------------------------------*/
