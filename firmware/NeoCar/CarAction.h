// Đổi dữ liệu Bluetooth thành hành động của xe.
//
// Laptop có thể gửi một chữ cái ("F") hoặc cả từ ("Forward\n"). Hành động luôn
// nằm ở chữ IN HOA đầu tiên, các chữ thường phía sau được bỏ qua, nên cùng một
// hàm đọc được cả hai kiểu mà không phải chờ hết từ.
// Lưu ý: đừng gửi từ viết hoa toàn bộ ("FORWARD"), vì chữ R sẽ thành rẽ phải.
#pragma once

enum CarAction {
  ACTION_NONE,  // không phải lệnh, bỏ qua
  ACTION_FORWARD,
  ACTION_BACKWARD,
  ACTION_LEFT,
  ACTION_RIGHT,
  ACTION_STOP
};

// Nhận một ký tự Bluetooth, trả về hành động tương ứng.
inline CarAction readAction(char c) {
  switch (c) {
    case 'F': return ACTION_FORWARD;   // "F" hoặc "Forward"
    case 'B': return ACTION_BACKWARD;  // "B" hoặc "Backward"
    case 'L': return ACTION_LEFT;      // "L" hoặc "Left"
    case 'R': return ACTION_RIGHT;     // "R" hoặc "Right"
    case 'S': return ACTION_STOP;      // "S" hoặc "Stop"
    default:  return ACTION_NONE;
  }
}

// Tên hành động, dùng để báo lại cho laptop.
inline const char *actionName(CarAction action) {
  switch (action) {
    case ACTION_FORWARD:  return "Forward";
    case ACTION_BACKWARD: return "Backward";
    case ACTION_LEFT:     return "Left";
    case ACTION_RIGHT:    return "Right";
    case ACTION_STOP:     return "Stop";
    default:              return "None";
  }
}
