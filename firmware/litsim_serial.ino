/* LitSim serial bridge firmware (Arduino / RP2040 / ESP32).
   Speaks the exact line protocol of litsim/hardware.py:

     host -> board :  C <u0> <u1> ...        command (force / torque per actuator)
     board -> host :  S <q0> ... <v0> ...    state (positions then velocities)

   The host runs the controller (u = -K x, or an RL policy); the board only
   measures and actuates. That is the sim-to-real contract: the SAME controller
   loop that drove the LoopbackBridge drives this board by swapping SerialBridge
   in - no controller changes.

   Bring-up:
     1. set PINS below for your encoders and motor driver
     2. flash, then from LitSim:
          from litsim.hardware import SerialBridge
          br = SerialBridge("/dev/ttyACM0", 115200)
   The loop rate (1 kHz) matches the protocol's expected control period.        */

#include <Arduino.h>

const long BAUD = 115200;
const int  NU = 1;          // number of actuators (commands)
const int  NQ = 2;          // number of joints you read (cart, hinge)
const float GEAR = 10.0;    // matches the model's actuator gear: ctrl -> force
const float CTRL_DT = 0.01; // 100 Hz control, like the model timestep
// TODO: map to your hardware. e.g. int ENC_PINS[NQ] = {2,3}; int PWM_PIN = 9;
#define ENCODER0_PIN 2
#define ENCODER1_PIN 3
#define MOTOR_PWM 9

unsigned long last_us = 0;
float pos[NQ] = {0, 0};
float vel[NQ] = {0, 0};
long enc[NQ] = {0, 0};
long enc_last[NQ] = {0, 0};
float cmd_u = 0;
char line[128];
int  len = 0;

float read_joints() {
  // TODO: replace with your encoder / IMU reads; here a 1k-tick scale to radians
  enc[0] = 0; enc[1] = 0;            // placeholder read
  float dt = CTRL_DT;
  for (int i = 0; i < NQ; i++) {
    float p = enc[i] / 1000.0;       // TODO: your scale
    vel[i] = (p - pos[i]) / dt;
    pos[i] = p;
  }
  return 0;
}
void apply_force(float u) {
  // TODO: write PWM to your driver. GEAR maps the model's ctrl unit to force.
  analogWrite(MOTOR_PWM, (int)constrain(u * 100, 0, 255));
}

void setup() {
  Serial.begin(BAUD);
  last_us = micros();
}

void loop() {
  // 1. drain any command from the host
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[len] = '\0'; len = 0;
      if (line[0] == 'C') {
        // parse:  C <u0> <u1> ...
        char *tok = strtok(line + 1, " ");
        for (int i = 0; i < NU && tok; i++) {
          cmd_u = atof(tok); tok = strtok(NULL, " ");
        }
      }
    } else if (len < 127) line[len++] = c;
  }

  // 2. at the control rate: actuate, then report state
  unsigned long now = micros();
  if (now - last_us >= (unsigned long)(CTRL_DT * 1e6)) {
    last_us = now;
    apply_force(cmd_u);
    read_joints();
    Serial.print("S");
    for (int i = 0; i < NQ; i++) { Serial.print(' '); Serial.print(pos[i], 6); }
    for (int i = 0; i < NQ; i++) { Serial.print(' '); Serial.print(vel[i], 6); }
    Serial.println();
  }
}
