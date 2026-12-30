namespace guomi {
// Keep non-KUDA builds independent of the KUDA loader and NVIDIA driver.
bool kuda_backend_available() { return false; }
} // namespace guomi
