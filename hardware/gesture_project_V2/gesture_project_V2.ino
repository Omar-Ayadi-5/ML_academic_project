// GESTO CLASS - numeric serial acquisition, compatible with the Python collector.
// Based on the group's gesture_project.ino; not yet tested on physical hardware.
// HC-SR04 ECHO (5 V) must be level-shifted to the ESP32's 3.3 V input.
constexpr int TRIG_PIN = 5;
constexpr int ECHO_PIN = 18;
constexpr int GREEN_LED = 22;
constexpr unsigned long PERIOD_MS = 100;

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(GREEN_LED, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  digitalWrite(GREEN_LED, HIGH);
}

void loop() {
  const unsigned long start = millis();
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  const unsigned long duration = pulseIn(ECHO_PIN, HIGH, 30000UL);
  if (duration > 0) {
    const float distance = duration * 0.0343f / 2.0f;
    if (distance >= 5.0f && distance <= 60.0f) {
      Serial.println(distance, 2);  // One float per line, no prefix or suffix.
    }
  }
  const unsigned long elapsed = millis() - start;
  if (elapsed < PERIOD_MS) delay(PERIOD_MS - elapsed);
}
