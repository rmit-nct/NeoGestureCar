// NEO Car: nhận lệnh Bluetooth (HC-08) từ NEO HandNav Car và điều khiển động cơ.
//
// HC-08 nối vào Serial: TXD -> chân 0, RXD -> chân 1 (qua cầu chia áp, RXD chỉ
// chịu 3.3V). Rút HC-08 ra khi nạp code.
// VIỆC CẦN LÀM: dán code động cơ của xe vào 6 hàm ngay bên dưới.

#include "CarAction.h"

const unsigned long BAUD = 9600;             // mặc định của HC-08
const unsigned long COMMAND_TIMEOUT = 300;   // ms không có lệnh thì tự dừng

CarAction currentAction = ACTION_STOP;
unsigned long lastCommandAt = 0;

// ---- Dán code động cơ của xe vào đây ----
void setupMotors()  { /* pinMode(...) */ }
void moveForward()  { /* xe đi tới */ }
void moveBackward() { /* xe lùi */ }
void turnLeft()     { /* xe rẽ trái */ }
void turnRight()    { /* xe rẽ phải */ }
void stopMotors()   { /* dừng tất cả động cơ */ }
// -----------------------------------------

void runAction(CarAction action) {
  switch (action) {
    case ACTION_FORWARD:  moveForward();  break;
    case ACTION_BACKWARD: moveBackward(); break;
    case ACTION_LEFT:     turnLeft();     break;
    case ACTION_RIGHT:    turnRight();    break;
    default:              stopMotors();   break;
  }
}

// Laptop gửi lặp lại liên tục; chỉ đổi động cơ và báo lại khi hành động thay đổi.
void setAction(CarAction action) {
  if (action == currentAction) return;
  currentAction = action;
  runAction(action);
  Serial.println(actionName(action));
}

void setup() {
  Serial.begin(BAUD);
  setupMotors();
  stopMotors();
}

void loop() {
  while (Serial.available() > 0) {
    CarAction action = readAction((char)Serial.read());
    if (action != ACTION_NONE) {
      lastCommandAt = millis();
      setAction(action);
    }
  }
  // Mất Bluetooth hoặc laptop bị treo: tự dừng xe.
  if (millis() - lastCommandAt > COMMAND_TIMEOUT) {
    setAction(ACTION_STOP);
  }
}
