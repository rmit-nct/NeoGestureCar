#include <SoftwareSerial.h>

SoftwareSerial hc08(10, 11);  // RX=D10, TX=D11; để D11 trống

const byte LEFT_IN1  = 6;
const byte LEFT_IN2  = 5;
const byte RIGHT_IN1 = 9;
const byte RIGHT_IN2 = 8;

const unsigned long TIMEOUT_MS = 600;
unsigned long lastCommandMs = 0;
bool moving = false;

void stopMotors() {
  digitalWrite(LEFT_IN1, LOW);
  digitalWrite(LEFT_IN2, LOW);
  digitalWrite(RIGHT_IN1, LOW);
  digitalWrite(RIGHT_IN2, LOW);
  moving = false;
}

void drive(bool left1, bool left2, bool right1, bool right2) {
  digitalWrite(LEFT_IN1, left1);
  digitalWrite(LEFT_IN2, left2);
  digitalWrite(RIGHT_IN1, right1);
  digitalWrite(RIGHT_IN2, right2);

  lastCommandMs = millis();
  moving = true;
}

void setup() {
  pinMode(LEFT_IN1, OUTPUT);
  pinMode(LEFT_IN2, OUTPUT);
  pinMode(RIGHT_IN1, OUTPUT);
  pinMode(RIGHT_IN2, OUTPUT);
  stopMotors();

  Serial.begin(115200);
  hc08.begin(9600);
  Serial.println("READY");
}

void loop() {
  while (hc08.available()) {
    char cmd = hc08.read();
    if (cmd >= 'a' && cmd <= 'z') cmd -= 32;  // Chấp nhận cả chữ thường

    Serial.print("Nhan: ");
    Serial.println(cmd);

    switch (cmd) {
      case 'A': drive(HIGH, LOW,  HIGH, LOW);  break; // Lên: tiến
      case 'D': drive(LOW, HIGH,  HIGH, LOW);  break; // Trái: xoay trái
      case 'C': drive(LOW, HIGH,  LOW, HIGH);  break; // Xuống: lùi
      case 'B': drive(HIGH, LOW,  LOW, HIGH);  break; // Phải: xoay phải
      case 'S': stopMotors();                 break; // Dừng, nếu app có nút S
    }
  }

  // Mất lệnh quá 0,6 giây thì dừng xe
  if (moving && millis() - lastCommandMs > TIMEOUT_MS) {
    stopMotors();
  }
}