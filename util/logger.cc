#include "oneinfer/logger.h"

#include <stdexcept>
#include <cstdio>
#include <cstdarg>
#include <ctime>
#include <cassert>
#include <cstring>
#include <cerrno>
#include <string>
#include <chrono>

namespace oneinfer {

static Logger::LogLevel initLogLevel() {
  return Logger::kInfo;
}

static Logger::LogLevel report_glevel = initLogLevel();

void Logger::SetLogLevel(Logger::LogLevel level) {
  report_glevel = level;
}

Logger::LogLevel Logger::GetLogLevel() {
  return report_glevel;
}

class LoggerImpl: public Logger {
 private:
  FILE* file_;
 public:
  LoggerImpl(FILE* f) : file_(f) { }
  virtual ~LoggerImpl() {
    if (file_ == stdout || file_ == stderr) {
      fflush(file_);
    } else {
      fclose(file_);
    }
  }

virtual void Logv(const char* format, va_list ap) {
  char buffer[500];
  for (int iter = 0; iter < 2; iter++) {
    char* base;
    int bufsize;
    if (iter == 0) {
      bufsize = sizeof(buffer);
      base = buffer;
    } else {
      bufsize = 30000;
      base = new char[bufsize];
    }
    char* p = base;
    char* limit = base + bufsize;

    auto now = std::chrono::system_clock::now();
    std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
    now.time_since_epoch()) % 1000;
    struct tm t;
#ifdef _WIN32
    localtime_s(&t, &seconds);
#else
    localtime_r(&seconds, &t);
#endif
    p += snprintf(p, limit - p,
                  "%04d/%02d/%02d-%02d:%02d:%02d.%03d ",
                  t.tm_year + 1900,
                  t.tm_mon + 1,
                  t.tm_mday,
                  t.tm_hour,
                  t.tm_min,
                  t.tm_sec,
                  static_cast<int>(millis.count()));

    // Print the message
    if (p < limit) {
      va_list backup_ap;
      va_copy(backup_ap, ap);
      p += vsnprintf(p, limit - p, format, backup_ap);
      va_end(backup_ap);
    }

    // Truncate to available space if necessary
    if (p >= limit) {
      if (iter == 0) {
        continue;       // Try again with larger buffer
      } else {
        p = limit - 1;
      }
    }

    // Add newline if necessary
    if (p == base || p[-1] != '\n') {
      *p++ = '\n';
    }

    assert(p <= limit);
    fwrite(base, 1, p - base, file_);
    fflush(file_);
    if (base != buffer) {
      delete[] base;
    }
    break;
  }
  }
};

void Log(Logger* log, Logger::LogLevel level, const char* format, ...) {
  if (log != nullptr && level <= report_glevel) {
    va_list ap;
    va_start(ap, format);
    log->Logv(format, ap);
    va_end(ap);
  }
}

Logger* NewLogger(const std::string& fname) {
  if (fname == "stdout") {
    return new LoggerImpl(stdout);
  }
  FILE* file = fopen(fname.c_str(), "w");
  if (file == nullptr) {
    throw std::runtime_error(fname + ": " + strerror(errno));
  } else {
    return new LoggerImpl(file);
  }
}

} // namespace oneinfer 
