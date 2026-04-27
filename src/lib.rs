#![no_std]

use core::cmp::Ordering;
use heapless::{Deque, Vec};

pub type Micros = u64;
pub type HalResult<T> = Result<T, HalError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalError {
    InvalidParameter,
    BufferFull,
    SafetyInterlock,
    BusFault,
    Timeout,
    SensorFault,
    OverTemp,
    OverCurrent,
    UnderVoltage,
    Estop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationalMode {
    Full,
    Degraded,
    Safe,
    Emergency,
}

impl OperationalMode {
    pub const fn speed_factor(self) -> f32 {
        match self {
            OperationalMode::Full => 1.0,
            OperationalMode::Degraded => 0.6,
            OperationalMode::Safe => 0.2,
            OperationalMode::Emergency => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyLimits {
    pub max_tilt_deg: f32,
    pub max_temp_c: f32,
    pub max_current_a: f32,
    pub min_bus_v: f32,
    pub max_bus_v: f32,
    pub max_loop_jitter_us: u32,
}

impl Default for SafetyLimits {
    fn default() -> Self {
        Self {
            max_tilt_deg: 35.0,
            max_temp_c: 85.0,
            max_current_a: 35.0,
            min_bus_v: 10.0,
            max_bus_v: 28.0,
            max_loop_jitter_us: 1_200,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SystemSnapshot {
    pub now_us: Micros,
    pub loop_time_us: u32,
    pub loop_jitter_us: u32,
    pub bus_v: f32,
    pub current_a: f32,
    pub max_temp_c: f32,
    pub tilt_deg: f32,
    pub can_tec: u8,
    pub imu_fresh: bool,
    pub bms_fresh: bool,
    pub rc_fresh: bool,
    pub motor_feedback_fresh: [bool; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyCause {
    None,
    Estop,
    Undervolt,
    Overvolt,
    OverTemp,
    OverCurrent,
    ExcessTilt,
    CommsLoss,
    BusOff,
    TimingFault,
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyState {
    pub cause: SafetyCause,
    pub latched: bool,
    pub last_trip_us: Micros,
}

impl Default for SafetyState {
    fn default() -> Self {
        Self { cause: SafetyCause::None, latched: false, last_trip_us: 0 }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RcCommand {
    pub vx_ms: f32,
    pub vy_ms: f32,
    pub wz_rads: f32,
    pub estop: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WheelTargets {
    pub rads: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct Kinematics {
    pub wheel_radius_m: f32,
    pub half_lx_m: f32,
    pub half_ly_m: f32,
}

impl Kinematics {
    pub const fn new(wheel_radius_m: f32, lx_m: f32, ly_m: f32) -> Self {
        Self { wheel_radius_m, half_lx_m: lx_m * 0.5, half_ly_m: ly_m * 0.5 }
    }

    pub fn inverse(&self, vx: f32, vy: f32, wz: f32) -> WheelTargets {
        let l = self.half_lx_m + self.half_ly_m;
        let r = self.wheel_radius_m.max(1e-6);
        WheelTargets {
            rads: [
                (vx - vy - wz * l) / r,
                (vx + vy + wz * l) / r,
                (vx + vy - wz * l) / r,
                (vx - vy + wz * l) / r,
            ],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Slew {
    pub value: f32,
    pub max_rate: f32,
}

impl Slew {
    pub const fn new(max_rate: f32) -> Self { Self { value: 0.0, max_rate } }
    pub fn update(&mut self, target: f32, dt_s: f32) -> f32 {
        if dt_s <= 0.0 { return self.value; }
        let max_d = self.max_rate * dt_s;
        let d = (target - self.value).clamp(-max_d, max_d);
        self.value += d;
        self.value
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Pid {
    kp: f32,
    ki: f32,
    kd: f32,
    i: f32,
    prev_e: f32,
    out_lim: f32,
    i_lim: f32,
    init: bool,
}

impl Pid {
    pub const fn new(kp: f32, ki: f32, kd: f32, out_lim: f32, i_lim: f32) -> Self {
        Self { kp, ki, kd, i: 0.0, prev_e: 0.0, out_lim, i_lim, init: false }
    }

    pub fn update(&mut self, sp: f32, pv: f32, dt_s: f32) -> f32 {
        if dt_s <= 0.0 || dt_s > 0.2 { return 0.0; }
        let e = sp - pv;
        self.i = (self.i + self.ki * e * dt_s).clamp(-self.i_lim, self.i_lim);
        let d = if self.init { self.kd * (e - self.prev_e) / dt_s } else { 0.0 };
        self.prev_e = e;
        self.init = true;
        (self.kp * e + self.i + d).clamp(-self.out_lim, self.out_lim)
    }

    pub fn reset(&mut self) { self.i = 0.0; self.prev_e = 0.0; self.init = false; }
}

pub trait Motors {
    fn set_velocity_targets(&mut self, target_rads: [f32; 4]) -> HalResult<()>;
    fn feedback_rads(&self) -> [f32; 4];
    fn max_temp_c(&self) -> f32;
    fn any_timeout(&self) -> bool;
}

pub trait Sensors {
    fn read_tilt_deg(&mut self) -> HalResult<f32>;
    fn read_bus_v(&mut self) -> HalResult<f32>;
    fn read_current_a(&mut self) -> HalResult<f32>;
}

pub trait SafetyIo {
    fn estop_pressed(&self) -> bool;
    fn cut_power(&mut self) -> HalResult<()>;
    fn arm_power(&mut self) -> HalResult<()>;
}

pub trait Clock {
    fn now_us(&self) -> Micros;
}

#[derive(Debug, Clone, Copy)]
pub struct ControllerParams {
    pub max_linear_ms: f32,
    pub max_angular_rads: f32,
    pub wheel_max_rads: f32,
    pub wheel_slew_rads2: f32,
    pub pid_kp: f32,
    pub pid_ki: f32,
    pub pid_kd: f32,
}

impl Default for ControllerParams {
    fn default() -> Self {
        Self {
            max_linear_ms: 2.0,
            max_angular_rads: 3.0,
            wheel_max_rads: 260.0,
            wheel_slew_rads2: 450.0,
            pid_kp: 0.8,
            pid_ki: 0.3,
            pid_kd: 0.02,
        }
    }
}

pub struct PremiumSafety {
    pub limits: SafetyLimits,
    pub state: SafetyState,
    pub rearm_delay_us: Micros,
}

impl PremiumSafety {
    pub const fn new(limits: SafetyLimits) -> Self {
        Self { limits, state: SafetyState { cause: SafetyCause::None, latched: false, last_trip_us: 0 }, rearm_delay_us: 2_000_000 }
    }

    pub fn evaluate(&mut self, s: &SystemSnapshot) -> Option<SafetyCause> {
        let cause = if s.tilt_deg.abs() > self.limits.max_tilt_deg {
            SafetyCause::ExcessTilt
        } else if s.max_temp_c > self.limits.max_temp_c {
            SafetyCause::OverTemp
        } else if s.current_a > self.limits.max_current_a {
            SafetyCause::OverCurrent
        } else if s.bus_v > 0.1 && s.bus_v < self.limits.min_bus_v {
            SafetyCause::Undervolt
        } else if s.bus_v > self.limits.max_bus_v {
            SafetyCause::Overvolt
        } else if s.can_tec >= 250 {
            SafetyCause::BusOff
        } else if !s.imu_fresh || !s.rc_fresh {
            SafetyCause::CommsLoss
        } else if s.loop_jitter_us > self.limits.max_loop_jitter_us {
            SafetyCause::TimingFault
        } else {
            SafetyCause::None
        };

        if cause != SafetyCause::None {
            self.state.cause = cause;
            self.state.latched = true;
            self.state.last_trip_us = s.now_us;
            Some(cause)
        } else {
            None
        }
    }

    pub fn can_rearm(&self, now_us: Micros) -> bool {
        self.state.latched && now_us.saturating_sub(self.state.last_trip_us) >= self.rearm_delay_us
    }

    pub fn clear_if_allowed(&mut self, now_us: Micros) -> bool {
        if self.can_rearm(now_us) {
            self.state = SafetyState::default();
            true
        } else {
            false
        }
    }
}

pub struct MotorController {
    pids: [Pid; 4],
    slews: [Slew; 4],
    params: ControllerParams,
}

impl MotorController {
    pub fn new(params: ControllerParams) -> Self {
        let pid = Pid::new(params.pid_kp, params.pid_ki, params.pid_kd, params.wheel_max_rads, 80.0);
        let slew = Slew::new(params.wheel_slew_rads2);
        Self { pids: [pid; 4], slews: [slew; 4], params }
    }

    pub fn apply(&mut self, target: [f32; 4], feedback: [f32; 4], dt_s: f32, mode: OperationalMode) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        let sf = mode.speed_factor();
        for i in 0..4 {
            let limited = (target[i] * sf).clamp(-self.params.wheel_max_rads, self.params.wheel_max_rads);
            let smooth = self.slews[i].update(limited, dt_s);
            out[i] = self.pids[i].update(smooth, feedback[i], dt_s);
        }
        out
    }

    pub fn reset(&mut self) {
        for pid in &mut self.pids { pid.reset(); }
        for slew in &mut self.slews { slew.value = 0.0; }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Boot,
    Armed,
    Disarmed,
    RcLost,
    RcRestored,
    SafetyTrip(SafetyCause),
    Rearmed,
    ModeChanged(OperationalMode),
}

pub struct EventBus {
    q: Deque<(Event, Micros), 32>,
    pub dropped: u32,
}

impl EventBus {
    pub const fn new() -> Self { Self { q: Deque::new(), dropped: 0 } }
    pub fn push(&mut self, ev: Event, now_us: Micros) {
        if self.q.push_back((ev, now_us)).is_err() {
            self.dropped += 1;
            let _ = self.q.pop_front();
            let _ = self.q.push_back((ev, now_us));
        }
    }
    pub fn pop(&mut self) -> Option<(Event, Micros)> { self.q.pop_front() }
}

pub struct RollingMetrics {
    loop_hist: [u32; 16],
    idx: usize,
}

impl RollingMetrics {
    pub const fn new() -> Self { Self { loop_hist: [0; 16], idx: 0 } }
    pub fn push_loop_time(&mut self, us: u32) {
        self.loop_hist[self.idx % 16] = us;
        self.idx = self.idx.wrapping_add(1);
    }
    pub fn jitter_us(&self) -> u32 {
        let mut v: Vec<u32, 16> = Vec::new();
        for &x in &self.loop_hist { let _ = v.push(x); }
        v.sort_unstable_by(|a, b| a.cmp(b));
        if v.is_empty() { return 0; }
        let min = v[0];
        let max = *v.last().unwrap_or(&min);
        max.saturating_sub(min)
    }
    pub fn avg_loop_us(&self) -> u32 {
        let s: u32 = self.loop_hist.iter().copied().sum();
        s / (self.loop_hist.len() as u32)
    }
}

pub struct HalV4<M: Motors, S: Sensors, SI: SafetyIo, C: Clock> {
    motors: M,
    sensors: S,
    safety_io: SI,
    clock: C,
    safety: PremiumSafety,
    controller: MotorController,
    kin: Kinematics,
    events: EventBus,
    metrics: RollingMetrics,
    mode: OperationalMode,
    last_loop_us: Micros,
    armed: bool,
}

impl<M: Motors, S: Sensors, SI: SafetyIo, C: Clock> HalV4<M, S, SI, C> {
    pub fn new(motors: M, sensors: S, safety_io: SI, clock: C, kin: Kinematics, limits: SafetyLimits, params: ControllerParams) -> Self {
        Self {
            motors,
            sensors,
            safety_io,
            clock,
            safety: PremiumSafety::new(limits),
            controller: MotorController::new(params),
            kin,
            events: EventBus::new(),
            metrics: RollingMetrics::new(),
            mode: OperationalMode::Safe,
            last_loop_us: 0,
            armed: false,
        }
    }

    pub fn boot(&mut self) -> HalResult<()> {
        self.events.push(Event::Boot, self.clock.now_us());
        self.arm_if_safe()
    }

    pub fn arm_if_safe(&mut self) -> HalResult<()> {
        if self.safety.state.latched { return Err(HalError::SafetyInterlock); }
        self.safety_io.arm_power()?;
        self.armed = true;
        self.mode = OperationalMode::Degraded;
        self.events.push(Event::Armed, self.clock.now_us());
        Ok(())
    }

    pub fn step(&mut self, rc: RcCommand) -> HalResult<()> {
        let now = self.clock.now_us();
        let dt_us = if self.last_loop_us == 0 { 10_000 } else { now.saturating_sub(self.last_loop_us) as u32 };
        self.last_loop_us = now;
        self.metrics.push_loop_time(dt_us);
        let dt_s = (dt_us as f32 / 1_000_000.0).clamp(0.0005, 0.05);

        let tilt = self.sensors.read_tilt_deg()?;
        let bus_v = self.sensors.read_bus_v()?;
        let current_a = self.sensors.read_current_a()?;
        let motor_fb = self.motors.feedback_rads();

        let snap = SystemSnapshot {
            now_us: now,
            loop_time_us: dt_us,
            loop_jitter_us: self.metrics.jitter_us(),
            bus_v,
            current_a,
            max_temp_c: self.motors.max_temp_c(),
            tilt_deg: tilt,
            can_tec: 0,
            imu_fresh: true,
            bms_fresh: true,
            rc_fresh: !rc.estop,
            motor_feedback_fresh: [!self.motors.any_timeout(); 4],
        };

        if rc.estop || self.safety_io.estop_pressed() {
            self.trip(SafetyCause::Estop, now)?;
            return Err(HalError::Estop);
        }

        if let Some(cause) = self.safety.evaluate(&snap) {
            self.trip(cause, now)?;
            return Err(HalError::SafetyInterlock);
        }

        self.update_mode(&snap);

        let cmd = RcCommand {
            vx_ms: rc.vx_ms.clamp(-2.5, 2.5),
            vy_ms: rc.vy_ms.clamp(-2.5, 2.5),
            wz_rads: rc.wz_rads.clamp(-3.5, 3.5),
            estop: false,
        };

        let wheels = self.kin.inverse(cmd.vx_ms, cmd.vy_ms, cmd.wz_rads);
        let out = self.controller.apply(wheels.rads, motor_fb, dt_s, self.mode);
        self.motors.set_velocity_targets(out)
    }

    pub fn try_rearm(&mut self) -> HalResult<()> {
        let now = self.clock.now_us();
        if self.safety.clear_if_allowed(now) {
            self.controller.reset();
            self.arm_if_safe()?;
            self.events.push(Event::Rearmed, now);
            Ok(())
        } else {
            Err(HalError::SafetyInterlock)
        }
    }

    pub fn poll_event(&mut self) -> Option<(Event, Micros)> { self.events.pop() }
    pub fn mode(&self) -> OperationalMode { self.mode }

    fn trip(&mut self, cause: SafetyCause, now: Micros) -> HalResult<()> {
        self.mode = OperationalMode::Emergency;
        self.armed = false;
        self.controller.reset();
        self.safety.state.cause = cause;
        self.safety.state.latched = true;
        self.safety.state.last_trip_us = now;
        self.safety_io.cut_power()?;
        self.events.push(Event::SafetyTrip(cause), now);
        self.events.push(Event::Disarmed, now);
        Ok(())
    }

    fn update_mode(&mut self, s: &SystemSnapshot) {
        let prev = self.mode;
        self.mode = if !self.armed {
            OperationalMode::Safe
        } else if s.max_temp_c > 75.0 || s.current_a > 0.85 * self.safety.limits.max_current_a {
            OperationalMode::Degraded
        } else {
            OperationalMode::Full
        };
        if self.mode != prev { self.events.push(Event::ModeChanged(self.mode), s.now_us); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TMotors;
    impl Motors for TMotors {
        fn set_velocity_targets(&mut self, _target_rads: [f32; 4]) -> HalResult<()> { Ok(()) }
        fn feedback_rads(&self) -> [f32; 4] { [0.0; 4] }
        fn max_temp_c(&self) -> f32 { 40.0 }
        fn any_timeout(&self) -> bool { false }
    }

    struct TSensors;
    impl Sensors for TSensors {
        fn read_tilt_deg(&mut self) -> HalResult<f32> { Ok(0.5) }
        fn read_bus_v(&mut self) -> HalResult<f32> { Ok(14.8) }
        fn read_current_a(&mut self) -> HalResult<f32> { Ok(3.0) }
    }

    struct TSafetyIo;
    impl SafetyIo for TSafetyIo {
        fn estop_pressed(&self) -> bool { false }
        fn cut_power(&mut self) -> HalResult<()> { Ok(()) }
        fn arm_power(&mut self) -> HalResult<()> { Ok(()) }
    }

    struct TClock { t: Micros }
    impl Clock for TClock { fn now_us(&self) -> Micros { self.t } }

    #[test]
    fn v4_step_nominal() {
        let mut hal = HalV4::new(
            TMotors,
            TSensors,
            TSafetyIo,
            TClock { t: 10_000 },
            Kinematics::new(0.05, 0.3, 0.25),
            SafetyLimits::default(),
            ControllerParams::default(),
        );
        assert!(hal.boot().is_ok());
        let res = hal.step(RcCommand { vx_ms: 0.4, vy_ms: 0.1, wz_rads: 0.2, estop: false });
        assert!(res.is_ok());
    }

    #[test]
    fn safety_trips_on_estop() {
        let mut hal = HalV4::new(
            TMotors,
            TSensors,
            TSafetyIo,
            TClock { t: 10_000 },
            Kinematics::new(0.05, 0.3, 0.25),
            SafetyLimits::default(),
            ControllerParams::default(),
        );
        let _ = hal.boot();
        let res = hal.step(RcCommand { vx_ms: 0.0, vy_ms: 0.0, wz_rads: 0.0, estop: true });
        assert!(res.is_err());
        assert_eq!(hal.mode(), OperationalMode::Emergency);
    }
}
