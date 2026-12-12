#pragma once

#include <string>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace oneinfer {

class Logger {
 public:
  enum LogLevel: int32_t {
    kFatal   = 0,
    kError   = 1,
    kWarning = 2,
    kInfo    = 3,
    kDebug   = 4,
  };

  static LogLevel GetLogLevel();
  static void SetLogLevel(LogLevel level);

  Logger() = default;
  virtual ~Logger() = default;

  // Write an entry to the log file with the specified format.
  virtual void Logv(const char* format, va_list ap) = 0;

  Logger(const Logger&) = delete;
  void operator=(const Logger&) = delete;
};

extern void Log(Logger* log, Logger::LogLevel level, const char* format, ...);

extern Logger* NewLogger(const std::string& fname);

} // namespace oneinfer
