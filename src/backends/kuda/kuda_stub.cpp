namespace guomi {
// This symbol belongs to the native OpenSMX ABI. The isolated v12
// OpenSMX::kuda target supplies its own implementation and dispatcher.
bool kuda_backend_available() { return false; }
} // namespace guomi
