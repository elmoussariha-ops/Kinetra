#![no_std]

// V5: Robot OS-like architecture with strict 5-layer separation:
// 1) HAL Layer, 2) Sensor Fusion, 3) World Model, 4) Decision Engine, 5) Control Execution.

pub type Micros = u64;
pub type HalResult<T> = Result<T, HalError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalError {
    InvalidParameter,
    Timeout,
    BufferFull,
    BusFault,
    SensorFault,
    SafetyInterlock,
    WatchdogExpired,
    Estop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationalMode {
    Boot,
    Standby,
    Teleop,
    Auto,
    Degraded,
    Safe,
    Emergency,
}

impl OperationalMode {
    pub const fn speed_factor(self) -> f32 {
        match self {
            OperationalMode::Boot => 0.0,
            OperationalMode::Standby => 0.0,
            OperationalMode::Teleop => 1.0,
            OperationalMode::Auto => 0.9,
            OperationalMode::Degraded => 0.5,
            OperationalMode::Safe => 0.15,
            OperationalMode::Emergency => 0.0,
        }
    }
}

impl Default for OperationalMode {
    fn default() -> Self { OperationalMode::Boot }
}

#[derive(Debug, Clone, Copy)]
pub struct LoopTiming {
    pub period_us: u32,
    pub max_jitter_us: u32,
}

impl Default for LoopTiming {
    fn default() -> Self {
        Self { period_us: 10_000, max_jitter_us: 1_000 } // 100 Hz
    }
}

// ============================================================================
// Layer 1: Hardware Abstraction Layer (strict boundary)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct RawImu {
    pub gyro_rads: [f32; 3],
    pub accel_ms2: [f32; 3],
    pub tilt_deg: f32,
    pub timestamp_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawPower {
    pub bus_v: f32,
    pub current_a: f32,
    pub timestamp_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawRange {
    pub range_m: f32,
    pub valid: bool,
    pub timestamp_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawRc {
    pub vx_ms: f32,
    pub vy_ms: f32,
    pub wz_rads: f32,
    pub autonomous_enable: bool,
    pub estop: bool,
    pub timestamp_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MotorFeedback {
    pub wheel_rads: [f32; 4],
    pub max_temp_c: f32,
    pub fresh: [bool; 4],
    pub timestamp_us: Micros,
}

pub trait HalClock {
    fn now_us(&self) -> Micros;
}

pub trait HalSensors {
    fn read_imu(&mut self) -> HalResult<RawImu>;
    fn read_power(&mut self) -> HalResult<RawPower>;
    fn read_range(&mut self) -> HalResult<RawRange>;
    fn read_rc(&mut self) -> HalResult<RawRc>;
}

pub trait HalActuators {
    fn write_wheel_targets(&mut self, wheel_rads: [f32; 4]) -> HalResult<()>;
    fn read_motor_feedback(&mut self) -> HalResult<MotorFeedback>;
    fn set_power_enabled(&mut self, enabled: bool) -> HalResult<()>;
    fn estop_pressed(&self) -> bool;
}

// ============================================================================
// Shared infrastructure: deterministic event bus, watchdogs, telemetry
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    BootComplete,
    RcFresh,
    RcLost,
    SafetyTrip(SafetyCause),
    SafetyRecovered,
    ModeChanged(OperationalMode),
    RecoveryStarted,
    RecoverySuccess,
    RecoveryFailed,
}

pub struct EventBus<const N: usize> {
    buf: [Option<(Event, Micros)>; N],
    head: usize,
    tail: usize,
    len: usize,
    pub dropped: u32,
}

impl<const N: usize> EventBus<N> {
    pub const fn new() -> Self {
        Self { buf: [None; N], head: 0, tail: 0, len: 0, dropped: 0 }
    }

    pub fn push(&mut self, event: Event, ts: Micros) {
        if N == 0 { self.dropped += 1; return; }
        if self.len == N {
            self.dropped += 1;
            self.head = (self.head + 1) % N;
            self.len -= 1;
        }
        self.buf[self.tail] = Some((event, ts));
        self.tail = (self.tail + 1) % N;
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<(Event, Micros)> {
        if self.len == 0 { return None; }
        let out = self.buf[self.head];
        self.buf[self.head] = None;
        self.head = (self.head + 1) % N;
        self.len -= 1;
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LoopWatchdog {
    pub max_gap_us: Micros,
    pub last_kick_us: Micros,
}

impl LoopWatchdog {
    pub const fn new(max_gap_us: Micros) -> Self {
        Self { max_gap_us, last_kick_us: 0 }
    }

    pub fn kick(&mut self, now_us: Micros) { self.last_kick_us = now_us; }

    pub fn expired(&self, now_us: Micros) -> bool {
        self.last_kick_us > 0 && now_us.saturating_sub(self.last_kick_us) > self.max_gap_us
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SubsystemWatchdog {
    pub imu_timeout_us: Micros,
    pub power_timeout_us: Micros,
    pub rc_timeout_us: Micros,
    pub motor_timeout_us: Micros,
}

impl Default for SubsystemWatchdog {
    fn default() -> Self {
        Self {
            imu_timeout_us: 120_000,
            power_timeout_us: 250_000,
            rc_timeout_us: 120_000,
            motor_timeout_us: 200_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetryFrame {
    pub ts_us: Micros,
    pub mode: OperationalMode,
    pub confidence_pct: u8,
    pub bus_v: f32,
    pub current_a: f32,
    pub tilt_deg: f32,
    pub x_m: f32,
    pub y_m: f32,
    pub yaw_rad: f32,
    pub latency_us: u32,
    pub jitter_us: u32,
    pub safety: SafetyCause,
}

pub struct Observability<const N: usize> {
    ring: [TelemetryFrame; N],
    idx: usize,
}

impl<const N: usize> Observability<N> {
    pub const fn new(default: TelemetryFrame) -> Self { Self { ring: [default; N], idx: 0 } }

    pub fn push(&mut self, frame: TelemetryFrame) {
        if N == 0 { return; }
        self.ring[self.idx % N] = frame;
        self.idx = self.idx.wrapping_add(1);
    }

    pub fn latest(&self) -> TelemetryFrame {
        if N == 0 { return TelemetryFrame::default(); }
        if self.idx == 0 { return self.ring[0]; }
        self.ring[(self.idx - 1) % N]
    }
}

// ============================================================================
// Layer 2: Sensor Fusion Layer
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct FusedState {
    pub tilt_deg: f32,
    pub yaw_rad: f32,
    pub bus_v: f32,
    pub current_a: f32,
    pub obstacle_m: f32,
    pub confidence: f32, // [0..1]
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy)]
pub struct FusionConfig {
    pub tilt_alpha: f32,
    pub yaw_alpha: f32,
    pub confidence_decay: f32,
    pub outlier_sigma: f32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self { tilt_alpha: 0.22, yaw_alpha: 0.08, confidence_decay: 0.96, outlier_sigma: 2.8 }
    }
}

#[derive(Debug, Clone, Copy)]
struct RunningStats {
    mean: f32,
    var: f32,
    init: bool,
}

impl RunningStats {
    const fn new() -> Self { Self { mean: 0.0, var: 1.0, init: false } }

    fn update(&mut self, x: f32, alpha: f32) {
        if !self.init {
            self.mean = x;
            self.var = 1.0;
            self.init = true;
            return;
        }
        let dx = x - self.mean;
        self.mean += alpha * dx;
        let v = dx * dx;
        self.var = (1.0 - alpha) * self.var + alpha * v;
        if self.var < 1e-4 { self.var = 1e-4; }
    }

    fn z_score(&self, x: f32) -> f32 {
        if !self.init { return 0.0; }
        (x - self.mean).abs() / approx_sqrt(self.var)
    }
}

fn approx_sqrt(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    let mut g = if x < 1.0 { 1.0 } else { x };
    for _ in 0..5 {
        g = 0.5 * (g + x / g);
    }
    g
}

pub struct SensorFusion {
    cfg: FusionConfig,
    tilt_lp: f32,
    yaw_lp: f32,
    tilt_stats: RunningStats,
    bus_stats: RunningStats,
    conf: f32,
}

impl SensorFusion {
    pub const fn new(cfg: FusionConfig) -> Self {
        Self {
            cfg,
            tilt_lp: 0.0,
            yaw_lp: 0.0,
            tilt_stats: RunningStats::new(),
            bus_stats: RunningStats::new(),
            conf: 1.0,
        }
    }

    pub fn update(&mut self, imu: RawImu, power: RawPower, range: RawRange, now_us: Micros) -> FusedState {
        self.tilt_stats.update(imu.tilt_deg, 0.1);
        self.bus_stats.update(power.bus_v, 0.05);

        let tilt_z = self.tilt_stats.z_score(imu.tilt_deg);
        let bus_z = self.bus_stats.z_score(power.bus_v);
        let mut valid_score = 1.0;
        if tilt_z > self.cfg.outlier_sigma { valid_score *= 0.55; }
        if bus_z > self.cfg.outlier_sigma { valid_score *= 0.55; }
        if !range.valid { valid_score *= 0.85; }

        self.conf = (self.conf * self.cfg.confidence_decay + (1.0 - self.cfg.confidence_decay) * valid_score)
            .clamp(0.0, 1.0);

        self.tilt_lp = self.cfg.tilt_alpha * imu.tilt_deg + (1.0 - self.cfg.tilt_alpha) * self.tilt_lp;
        self.yaw_lp = self.cfg.yaw_alpha * imu.gyro_rads[2] + (1.0 - self.cfg.yaw_alpha) * self.yaw_lp;

        FusedState {
            tilt_deg: self.tilt_lp,
            yaw_rad: self.yaw_lp,
            bus_v: power.bus_v,
            current_a: power.current_a,
            obstacle_m: if range.valid { range.range_m } else { f32::INFINITY },
            confidence: self.conf,
            ts_us: now_us,
        }
    }
}

// ============================================================================
// Layer 3: World Model Layer
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Pose2D {
    pub x_m: f32,
    pub y_m: f32,
    pub yaw_rad: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorldModel {
    pub pose: Pose2D,
    pub fused: FusedState,
    pub rc: RawRc,
    pub motors: MotorFeedback,
    pub environment_risk: f32, // [0..1]
    pub system_health: f32,    // [0..1]
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldConfig {
    pub wheel_radius_m: f32,
    pub half_lx_m: f32,
    pub half_ly_m: f32,
}

impl WorldConfig {
    pub const fn new(wheel_radius_m: f32, lx_m: f32, ly_m: f32) -> Self {
        Self { wheel_radius_m, half_lx_m: lx_m * 0.5, half_ly_m: ly_m * 0.5 }
    }
}

pub struct WorldBuilder {
    cfg: WorldConfig,
    last_ts_us: Micros,
}

impl WorldBuilder {
    pub const fn new(cfg: WorldConfig) -> Self { Self { cfg, last_ts_us: 0 } }

    pub fn update(&mut self, model: &mut WorldModel, fused: FusedState, rc: RawRc, motors: MotorFeedback) {
        let dt_s = if self.last_ts_us == 0 {
            0.01
        } else {
            (fused.ts_us.saturating_sub(self.last_ts_us) as f32 / 1_000_000.0).clamp(0.0005, 0.05)
        };
        self.last_ts_us = fused.ts_us;

        let r = self.cfg.wheel_radius_m.max(1e-6);
        let l = self.cfg.half_lx_m + self.cfg.half_ly_m;
        let w = motors.wheel_rads;
        let vx = r * 0.25 * (w[0] + w[1] + w[2] + w[3]);
        let vy = r * 0.25 * (-w[0] + w[1] + w[2] - w[3]);
        let omega = r / (4.0 * l.max(1e-4)) * (-w[0] + w[1] - w[2] + w[3]);

        let ct = fast_cos(model.pose.yaw_rad);
        let st = fast_sin(model.pose.yaw_rad);
        model.pose.x_m += (ct * vx - st * vy) * dt_s;
        model.pose.y_m += (st * vx + ct * vy) * dt_s;
        model.pose.yaw_rad = wrap_angle(model.pose.yaw_rad + omega * dt_s);

        let obstacle_risk = if fused.obstacle_m.is_finite() {
            (1.0 - (fused.obstacle_m / 2.0)).clamp(0.0, 1.0)
        } else {
            0.2
        };
        let freshness_penalty = if rc.timestamp_us > 0 && fused.ts_us.saturating_sub(rc.timestamp_us) > 120_000 { 0.25 } else { 0.0 };
        model.environment_risk = (0.6 * obstacle_risk + 0.4 * (1.0 - fused.confidence)).clamp(0.0, 1.0);
        model.system_health = (1.0 - model.environment_risk - freshness_penalty).clamp(0.0, 1.0);

        model.fused = fused;
        model.rc = rc;
        model.motors = motors;
        model.ts_us = fused.ts_us;
    }
}

fn fast_sin(x: f32) -> f32 {
    let x = wrap_angle(x);
    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0))
}
fn fast_cos(x: f32) -> f32 { fast_sin(x + core::f32::consts::FRAC_PI_2) }
fn wrap_angle(mut a: f32) -> f32 {
    let pi = core::f32::consts::PI;
    let two_pi = 2.0 * pi;
    while a > pi { a -= two_pi; }
    while a < -pi { a += two_pi; }
    a
}

// ============================================================================
// Layer 4: Decision Engine Layer
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IntentMode {
    Hold,
    Teleop,
    Navigate,
    SafeStop,
}

impl Default for IntentMode {
    fn default() -> Self { IntentMode::Hold }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MotionIntent {
    pub vx_ms: f32,
    pub vy_ms: f32,
    pub wz_rads: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DecisionOutput {
    pub intent: MotionIntent,
    pub mode: IntentMode,
}

pub trait DecisionPlugin {
    fn update(&mut self, world: &WorldModel, proposed: &mut DecisionOutput);
}

pub struct DecisionEngine<P: DecisionPlugin> {
    plugin: P,
}

impl<P: DecisionPlugin> DecisionEngine<P> {
    pub const fn new(plugin: P) -> Self { Self { plugin } }

    pub fn decide(&mut self, world: &WorldModel, op_mode: OperationalMode) -> DecisionOutput {
        let mut out = if op_mode == OperationalMode::Emergency || op_mode == OperationalMode::Safe {
            DecisionOutput { intent: MotionIntent::default(), mode: IntentMode::SafeStop }
        } else if world.rc.autonomous_enable {
            // baseline autonomy policy (replaceable by plugin)
            DecisionOutput {
                intent: MotionIntent {
                    vx_ms: (0.4 * (1.0 - world.environment_risk)).clamp(0.0, 0.4),
                    vy_ms: 0.0,
                    wz_rads: 0.2 * (0.5 - world.environment_risk),
                },
                mode: IntentMode::Navigate,
            }
        } else {
            DecisionOutput {
                intent: MotionIntent { vx_ms: world.rc.vx_ms, vy_ms: world.rc.vy_ms, wz_rads: world.rc.wz_rads },
                mode: IntentMode::Teleop,
            }
        };
        self.plugin.update(world, &mut out);
        out
    }
}

pub struct NullDecisionPlugin;
impl DecisionPlugin for NullDecisionPlugin {
    fn update(&mut self, _world: &WorldModel, _proposed: &mut DecisionOutput) {}
}

// ============================================================================
// Layer 5: Control Execution Layer + isolated Safety Kernel
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SafetyCause {
    None,
    Estop,
    LoopTimeout,
    SensorTimeout,
    OverTilt,
    PowerFault,
    OverTemp,
    ExcessRisk,
}

impl Default for SafetyCause {
    fn default() -> Self { SafetyCause::None }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyKernelConfig {
    pub max_tilt_deg: f32,
    pub min_bus_v: f32,
    pub max_bus_v: f32,
    pub max_temp_c: f32,
    pub max_risk: f32,
}

impl Default for SafetyKernelConfig {
    fn default() -> Self {
        Self {
            max_tilt_deg: 35.0,
            min_bus_v: 10.2,
            max_bus_v: 28.2,
            max_temp_c: 85.0,
            max_risk: 0.82,
        }
    }
}

pub struct SafetyKernel {
    cfg: SafetyKernelConfig,
    pub latched: bool,
    pub cause: SafetyCause,
    trip_us: Micros,
    rearm_delay_us: Micros,
}

impl SafetyKernel {
    pub const fn new(cfg: SafetyKernelConfig) -> Self {
        Self { cfg, latched: false, cause: SafetyCause::None, trip_us: 0, rearm_delay_us: 2_000_000 }
    }

    pub fn validate(&mut self, world: &WorldModel, wd: &SubsystemWatchdog) -> Option<SafetyCause> {
        let now = world.ts_us;
        let cause = if world.rc.estop {
            SafetyCause::Estop
        } else if world.fused.tilt_deg.abs() > self.cfg.max_tilt_deg {
            SafetyCause::OverTilt
        } else if world.fused.bus_v > 0.1 && (world.fused.bus_v < self.cfg.min_bus_v || world.fused.bus_v > self.cfg.max_bus_v) {
            SafetyCause::PowerFault
        } else if world.motors.max_temp_c > self.cfg.max_temp_c {
            SafetyCause::OverTemp
        } else if world.environment_risk > self.cfg.max_risk {
            SafetyCause::ExcessRisk
        } else if stale(world.ts_us, world.fused.ts_us, wd.imu_timeout_us)
            || stale(world.ts_us, world.rc.timestamp_us, wd.rc_timeout_us)
            || stale(world.ts_us, world.motors.timestamp_us, wd.motor_timeout_us)
        {
            SafetyCause::SensorTimeout
        } else {
            SafetyCause::None
        };

        if cause != SafetyCause::None {
            self.latched = true;
            self.cause = cause;
            self.trip_us = now;
            return Some(cause);
        }
        None
    }

    pub fn can_rearm(&self, now_us: Micros) -> bool {
        self.latched && now_us.saturating_sub(self.trip_us) >= self.rearm_delay_us
    }

    pub fn clear(&mut self, now_us: Micros) -> bool {
        if self.can_rearm(now_us) {
            self.latched = false;
            self.cause = SafetyCause::None;
            true
        } else {
            false
        }
    }
}

fn stale(now: Micros, ts: Micros, timeout: Micros) -> bool {
    ts == 0 || now.saturating_sub(ts) > timeout
}

#[derive(Debug, Clone, Copy)]
pub struct ControlConfig {
    pub wheel_radius_m: f32,
    pub half_lx_m: f32,
    pub half_ly_m: f32,
    pub max_linear_ms: f32,
    pub max_angular_rads: f32,
    pub wheel_max_rads: f32,
    pub wheel_accel_rads2: f32,
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            wheel_radius_m: 0.05,
            half_lx_m: 0.15,
            half_ly_m: 0.125,
            max_linear_ms: 2.0,
            max_angular_rads: 3.0,
            wheel_max_rads: 260.0,
            wheel_accel_rads2: 420.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SlewLimit {
    cur: f32,
    max_rate: f32,
}

impl SlewLimit {
    const fn new(max_rate: f32) -> Self { Self { cur: 0.0, max_rate } }
    fn update(&mut self, target: f32, dt_s: f32) -> f32 {
        if dt_s <= 0.0 { return self.cur; }
        let md = self.max_rate * dt_s;
        let d = (target - self.cur).clamp(-md, md);
        self.cur += d;
        self.cur
    }
}

pub struct ControlExecution {
    cfg: ControlConfig,
    slew: [SlewLimit; 4],
}

impl ControlExecution {
    pub fn new(cfg: ControlConfig) -> Self {
        Self { cfg, slew: [SlewLimit::new(cfg.wheel_accel_rads2); 4] }
    }

    pub fn compute_wheels(&mut self, intent: MotionIntent, mode: OperationalMode, dt_s: f32) -> [f32; 4] {
        let sf = mode.speed_factor();
        let vx = intent.vx_ms.clamp(-self.cfg.max_linear_ms, self.cfg.max_linear_ms) * sf;
        let vy = intent.vy_ms.clamp(-self.cfg.max_linear_ms, self.cfg.max_linear_ms) * sf;
        let wz = intent.wz_rads.clamp(-self.cfg.max_angular_rads, self.cfg.max_angular_rads) * sf;

        let l = self.cfg.half_lx_m + self.cfg.half_ly_m;
        let r = self.cfg.wheel_radius_m.max(1e-6);
        let target = [
            (vx - vy - wz * l) / r,
            (vx + vy + wz * l) / r,
            (vx + vy - wz * l) / r,
            (vx - vy + wz * l) / r,
        ];

        let mut out = [0.0; 4];
        for i in 0..4 {
            let t = target[i].clamp(-self.cfg.wheel_max_rads, self.cfg.wheel_max_rads);
            out[i] = self.slew[i].update(t, dt_s);
        }
        out
    }

    pub fn stop(&mut self) -> [f32; 4] {
        for s in &mut self.slew { s.cur = 0.0; }
        [0.0; 4]
    }
}

// ============================================================================
// Recovery Manager (system-level auto-recovery)
// ============================================================================

pub struct RecoveryManager {
    pub attempts: u8,
    pub max_attempts: u8,
    pub cooldown_us: Micros,
    last_attempt_us: Micros,
}

impl Default for RecoveryManager {
    fn default() -> Self {
        Self { attempts: 0, max_attempts: 3, cooldown_us: 1_000_000, last_attempt_us: 0 }
    }
}

impl RecoveryManager {
    pub fn should_attempt(&self, now_us: Micros) -> bool {
        self.attempts < self.max_attempts && now_us.saturating_sub(self.last_attempt_us) >= self.cooldown_us
    }

    pub fn mark_attempt(&mut self, now_us: Micros) {
        self.attempts = self.attempts.saturating_add(1);
        self.last_attempt_us = now_us;
    }

    pub fn mark_success(&mut self) {
        self.attempts = 0;
        self.last_attempt_us = 0;
    }
}

// ============================================================================
// Orchestrator V5 (deterministic real-time loop)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct V5Config {
    pub timing: LoopTiming,
    pub fusion: FusionConfig,
    pub world: WorldConfig,
    pub safety: SafetyKernelConfig,
    pub control: ControlConfig,
    pub watchdog: SubsystemWatchdog,
}

impl Default for V5Config {
    fn default() -> Self {
        Self {
            timing: LoopTiming::default(),
            fusion: FusionConfig::default(),
            world: WorldConfig::new(0.05, 0.30, 0.25),
            safety: SafetyKernelConfig::default(),
            control: ControlConfig::default(),
            watchdog: SubsystemWatchdog::default(),
        }
    }
}

pub struct RobotOsV5<S: HalSensors, A: HalActuators, C: HalClock, P: DecisionPlugin> {
    sensors: S,
    actuators: A,
    clock: C,

    fusion: SensorFusion,
    world_builder: WorldBuilder,
    world: WorldModel,
    decision: DecisionEngine<P>,
    control: ControlExecution,
    safety: SafetyKernel,
    recovery: RecoveryManager,

    loop_wd: LoopWatchdog,
    subsystem_wd: SubsystemWatchdog,

    pub mode: OperationalMode,
    pub events: EventBus<64>,
    pub telemetry: Observability<64>,
    last_tick_us: Micros,
    jitter_hist: [u32; 16],
    jitter_idx: usize,
}

impl<S: HalSensors, A: HalActuators, C: HalClock, P: DecisionPlugin> RobotOsV5<S, A, C, P> {
    pub fn new(sensors: S, actuators: A, clock: C, plugin: P, cfg: V5Config) -> Self {
        Self {
            sensors,
            actuators,
            clock,
            fusion: SensorFusion::new(cfg.fusion),
            world_builder: WorldBuilder::new(cfg.world),
            world: WorldModel::default(),
            decision: DecisionEngine::new(plugin),
            control: ControlExecution::new(cfg.control),
            safety: SafetyKernel::new(cfg.safety),
            recovery: RecoveryManager::default(),
            loop_wd: LoopWatchdog::new((cfg.timing.period_us as u64) * 3),
            subsystem_wd: cfg.watchdog,
            mode: OperationalMode::Boot,
            events: EventBus::new(),
            telemetry: Observability::new(TelemetryFrame::default()),
            last_tick_us: 0,
            jitter_hist: [0; 16],
            jitter_idx: 0,
        }
    }

    pub fn boot(&mut self) -> HalResult<()> {
        self.actuators.set_power_enabled(true)?;
        self.mode = OperationalMode::Standby;
        let now = self.clock.now_us();
        self.loop_wd.kick(now);
        self.events.push(Event::BootComplete, now);
        Ok(())
    }

    pub fn tick(&mut self) -> HalResult<()> {
        let now = self.clock.now_us();
        let dt_us = if self.last_tick_us == 0 { 10_000 } else { now.saturating_sub(self.last_tick_us) as u32 };
        self.last_tick_us = now;
        self.update_jitter(dt_us);

        if self.loop_wd.expired(now) {
            self.trip(SafetyCause::LoopTimeout, now)?;
            return Err(HalError::WatchdogExpired);
        }
        self.loop_wd.kick(now);

        // Layer 1 acquisition
        let imu = self.sensors.read_imu()?;
        let power = self.sensors.read_power()?;
        let range = self.sensors.read_range()?;
        let rc = self.sensors.read_rc()?;
        let motors = self.actuators.read_motor_feedback()?;

        if rc.estop || self.actuators.estop_pressed() {
            self.trip(SafetyCause::Estop, now)?;
            return Err(HalError::Estop);
        }

        // Layer 2 fusion
        let fused = self.fusion.update(imu, power, range, now);

        // Layer 3 world model
        self.world_builder.update(&mut self.world, fused, rc, motors);

        // Layer 5 safety kernel (strict pre-action validation)
        if let Some(cause) = self.safety.validate(&self.world, &self.subsystem_wd) {
            self.trip(cause, now)?;
            return Err(HalError::SafetyInterlock);
        }

        self.update_mode_from_world();

        // Layer 4 decision
        let plan = self.decision.decide(&self.world, self.mode);

        // Layer 5 execution
        let dt_s = (dt_us as f32 / 1_000_000.0).clamp(0.0005, 0.05);
        let wheels = self.control.compute_wheels(plan.intent, self.mode, dt_s);
        self.actuators.write_wheel_targets(wheels)?;

        self.publish_telemetry(now, dt_us);
        Ok(())
    }

    pub fn try_auto_recover(&mut self) -> HalResult<bool> {
        let now = self.clock.now_us();
        if !self.safety.latched { return Ok(true); }
        if !self.recovery.should_attempt(now) { return Ok(false); }

        self.recovery.mark_attempt(now);
        self.events.push(Event::RecoveryStarted, now);

        if self.safety.clear(now) {
            self.control.stop();
            self.actuators.set_power_enabled(true)?;
            self.mode = OperationalMode::Standby;
            self.recovery.mark_success();
            self.events.push(Event::SafetyRecovered, now);
            self.events.push(Event::RecoverySuccess, now);
            Ok(true)
        } else {
            self.events.push(Event::RecoveryFailed, now);
            Ok(false)
        }
    }

    fn trip(&mut self, cause: SafetyCause, now: Micros) -> HalResult<()> {
        self.mode = OperationalMode::Emergency;
        self.control.stop();
        self.actuators.write_wheel_targets([0.0; 4])?;
        self.actuators.set_power_enabled(false)?;
        self.safety.latched = true;
        self.safety.cause = cause;
        self.events.push(Event::SafetyTrip(cause), now);
        Ok(())
    }

    fn update_mode_from_world(&mut self) {
        let prev = self.mode;
        self.mode = if self.safety.latched {
            OperationalMode::Emergency
        } else if self.world.system_health < 0.35 {
            OperationalMode::Safe
        } else if self.world.system_health < 0.65 {
            OperationalMode::Degraded
        } else if self.world.rc.autonomous_enable {
            OperationalMode::Auto
        } else {
            OperationalMode::Teleop
        };
        if self.mode != prev {
            self.events.push(Event::ModeChanged(self.mode), self.world.ts_us);
        }
    }

    fn update_jitter(&mut self, loop_us: u32) {
        self.jitter_hist[self.jitter_idx % 16] = loop_us;
        self.jitter_idx = self.jitter_idx.wrapping_add(1);
    }

    fn jitter_us(&self) -> u32 {
        let mut min = u32::MAX;
        let mut max = 0u32;
        for &v in &self.jitter_hist {
            if v == 0 { continue; }
            if v < min { min = v; }
            if v > max { max = v; }
        }
        if min == u32::MAX { 0 } else { max.saturating_sub(min) }
    }

    fn publish_telemetry(&mut self, now: Micros, latency_us: u32) {
        self.telemetry.push(TelemetryFrame {
            ts_us: now,
            mode: self.mode,
            confidence_pct: (self.world.fused.confidence * 100.0) as u8,
            bus_v: self.world.fused.bus_v,
            current_a: self.world.fused.current_a,
            tilt_deg: self.world.fused.tilt_deg,
            x_m: self.world.pose.x_m,
            y_m: self.world.pose.y_m,
            yaw_rad: self.world.pose.yaw_rad,
            latency_us,
            jitter_us: self.jitter_us(),
            safety: self.safety.cause,
        });
    }
}

// ============================================================================
// Tests (no external deps)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct TClock { now: Micros }
    impl HalClock for TClock { fn now_us(&self) -> Micros { self.now } }

    struct TSensors {
        imu: RawImu,
        power: RawPower,
        range: RawRange,
        rc: RawRc,
    }
    impl HalSensors for TSensors {
        fn read_imu(&mut self) -> HalResult<RawImu> { Ok(self.imu) }
        fn read_power(&mut self) -> HalResult<RawPower> { Ok(self.power) }
        fn read_range(&mut self) -> HalResult<RawRange> { Ok(self.range) }
        fn read_rc(&mut self) -> HalResult<RawRc> { Ok(self.rc) }
    }

    struct TAct {
        last: [f32; 4],
        mfb: MotorFeedback,
        pwr: bool,
        estop: bool,
    }
    impl HalActuators for TAct {
        fn write_wheel_targets(&mut self, wheel_rads: [f32; 4]) -> HalResult<()> { self.last = wheel_rads; Ok(()) }
        fn read_motor_feedback(&mut self) -> HalResult<MotorFeedback> { Ok(self.mfb) }
        fn set_power_enabled(&mut self, enabled: bool) -> HalResult<()> { self.pwr = enabled; Ok(()) }
        fn estop_pressed(&self) -> bool { self.estop }
    }

    #[test]
    fn v5_tick_nominal() {
        let sensors = TSensors {
            imu: RawImu { tilt_deg: 2.0, timestamp_us: 10_000, ..RawImu::default() },
            power: RawPower { bus_v: 14.8, current_a: 3.0, timestamp_us: 10_000 },
            range: RawRange { range_m: 1.5, valid: true, timestamp_us: 10_000 },
            rc: RawRc { vx_ms: 0.4, vy_ms: 0.0, wz_rads: 0.1, autonomous_enable: false, estop: false, timestamp_us: 10_000 },
        };
        let acts = TAct { last: [0.0; 4], mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 40.0, fresh: [true; 4], timestamp_us: 10_000 }, pwr: false, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV5::new(sensors, acts, clock, NullDecisionPlugin, V5Config::default());
        assert!(os.boot().is_ok());
        assert!(os.tick().is_ok());
        assert!(matches!(os.mode, OperationalMode::Teleop | OperationalMode::Degraded | OperationalMode::Auto));
    }

    #[test]
    fn v5_estop_trips() {
        let sensors = TSensors {
            imu: RawImu { tilt_deg: 1.0, timestamp_us: 10_000, ..RawImu::default() },
            power: RawPower { bus_v: 14.8, current_a: 2.0, timestamp_us: 10_000 },
            range: RawRange { range_m: 2.0, valid: true, timestamp_us: 10_000 },
            rc: RawRc { estop: true, timestamp_us: 10_000, ..RawRc::default() },
        };
        let acts = TAct { last: [0.0; 4], mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 35.0, fresh: [true; 4], timestamp_us: 10_000 }, pwr: true, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV5::new(sensors, acts, clock, NullDecisionPlugin, V5Config::default());
        let _ = os.boot();
        let out = os.tick();
        assert!(out.is_err());
        assert_eq!(os.mode, OperationalMode::Emergency);
    }

    #[test]
    fn v5_auto_recovery_flow() {
        let sensors = TSensors {
            imu: RawImu { tilt_deg: 1.0, timestamp_us: 10_000, ..RawImu::default() },
            power: RawPower { bus_v: 14.8, current_a: 2.0, timestamp_us: 10_000 },
            range: RawRange { range_m: 2.0, valid: true, timestamp_us: 10_000 },
            rc: RawRc { estop: true, timestamp_us: 10_000, ..RawRc::default() },
        };
        let acts = TAct { last: [0.0; 4], mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 35.0, fresh: [true; 4], timestamp_us: 10_000 }, pwr: true, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV5::new(sensors, acts, clock, NullDecisionPlugin, V5Config::default());
        let _ = os.boot();
        let _ = os.tick();
        assert_eq!(os.mode, OperationalMode::Emergency);

        os.recovery.cooldown_us = 0;
        os.safety.latched = true;
        os.safety.cause = SafetyCause::Estop;
        os.safety.clear(3_000_000);
        assert!(os.try_auto_recover().is_ok());
    }
}
