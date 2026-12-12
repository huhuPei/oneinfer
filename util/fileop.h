#pragma once

#include <cassert>
#include <cstring>
#include <cerrno>
#include <vector>
#include <string>
#include <stdexcept>
#include <filesystem>

namespace oneinfer {

namespace fs = std::filesystem;

inline void EnsureParentDirectories(const fs::path& path) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
}

inline bool FileExists(const fs::path& path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec);
}

std::string ParentPath(const fs::path& path) {
  fs::path parent = path.parent_path();
  return parent.string();
}

inline std::vector<char> ReadBinaryFile(const std::string& file_path) {
  FILE* fp = fopen(file_path.c_str(), "rb");
  if (fp == nullptr) {
    throw std::runtime_error(file_path + ": " + strerror(errno)); 
  }

  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    throw std::runtime_error(file_path + ": "+ strerror(errno)); 
  }
  
  long file_len = ftell(fp);
  if (file_len <= 0) {
    fclose(fp);
    throw std::runtime_error(file_path + ": " + "empty file."); 
  }

  size_t byte_count = static_cast<size_t>(file_len);
  rewind(fp);
  std::vector<char> bytes;
  bytes.resize(byte_count);
  if (size_t n = fread(bytes.data(), 1, byte_count, fp) < byte_count) {
    fclose(fp);
    throw std::runtime_error(file_path + ": " + "partial read." + strerror(errno)); 
  }

  fclose(fp);
  return bytes;
}

// Allow pass the file does not exist or no-file type
inline std::vector<char> ReadOptionalBinaryFile(const std::string& file_path) {
  if (file_path.empty() || !FileExists(file_path)) {
    return {};
  }
  return ReadBinaryFile(file_path);
}

inline void WriteBinaryFile(const std::string& file_path, const char* data, size_t byte_count) {
  EnsureParentDirectories(file_path);
  FILE* fp = fopen(file_path.c_str(), "wb");
  if (fp == nullptr) {
    throw std::runtime_error(file_path + ": " + strerror(errno)); 
  }
  if (fwrite(data, 1, byte_count, fp) < byte_count) {
    fclose(fp);
    throw std::runtime_error(file_path + ": " + "partial write." + strerror(errno)); 
  }
  fclose(fp);
}

} // namespace oneinfer
