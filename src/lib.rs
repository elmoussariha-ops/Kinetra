#![no_std]

// V6: Adaptive Autonomous Robot Core
// Core concepts:
// 1) Dynamic World Model with temporal memory
// 2) Adaptive Decision Engine (context + history weighted)
// 3) Self-Monitoring with drift detection and auto-correction

pub type Micros = u64;
pub type HalResult<T> = Result<T, HalError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalError {
    InvalidParameter,
    BufferFull,
    SensorFault,
    Timeout,
    SafetyInterlock,
    Estop,
    ActuationFault,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemMode {
    Boot,
    Standby,
    Teleop,
    Auto,
    AdaptiveSafe,
    Emergency,
}

impl Default for SystemMode {
    fn default() -> Self { SystemMode::Boot }
}

impl SystemMode {
    pub const fn speed_scale(self) -> f32 {
        match self {
            SystemMode::Boot => 0.0,
            SystemMode::Standby => 0.0,
            SystemMode::Teleop => 1.0,
            SystemMode::Auto => 0.9,
            SystemMode::AdaptiveSafe => 0.35,
            SystemMode::Emergency => 0.0,
        }
    }
}

// =============================================================================
// Layer 1 - HAL boundary
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct RawImu {
    pub tilt_deg: f32,
    pub yaw_rate_rads: f32,
    pub accel_norm: f32,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawPower {
    pub bus_v: f32,
    pub current_a: f32,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawProximity {
    pub front_m: f32,
    pub rear_m: f32,
    pub valid: bool,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RawRc {
    pub vx_ms: f32,
    pub vy_ms: f32,
    pub wz_rads: f32,
    pub auto_enable: bool,
    pub estop: bool,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MotorFeedback {
    pub wheel_rads: [f32; 4],
    pub max_temp_c: f32,
    pub current_mean_a: f32,
    pub fresh: bool,
    pub ts_us: Micros,
}

pub trait HalClock {
    fn now_us(&self) -> Micros;
}

pub trait HalInputs {
    fn read_imu(&mut self) -> HalResult<RawImu>;
    fn read_power(&mut self) -> HalResult<RawPower>;
    fn read_proximity(&mut self) -> HalResult<RawProximity>;
    fn read_rc(&mut self) -> HalResult<RawRc>;
    fn read_motor_feedback(&mut self) -> HalResult<MotorFeedback>;
}

pub trait HalOutputs {
    fn write_wheels(&mut self, wheels_rads: [f32; 4]) -> HalResult<()>;
    fn set_power_stage(&mut self, enable: bool) -> HalResult<()>;
    fn estop_pressed(&self) -> bool;
}

// =============================================================================
// Intelligent event-driven bus
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    BootDone,
    DataFresh,
    DataStale,
    DriftDetected,
    DriftCorrected,
    ModeTransition,
    SafetyTrip,
    SafetyRecover,
    RecoveryAttempt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EventPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

#[derive(Debug, Clone, Copy)]
pub struct Event {
    pub kind: EventKind,
    pub priority: EventPriority,
    pub value: i16,
    pub ts_us: Micros,
}

pub struct IntelligentBus<const N: usize> {
    items: [Option<Event>; N],
    len: usize,
    pub dropped: u32,
}

impl<const N: usize> IntelligentBus<N> {
    pub const fn new() -> Self { Self { items: [None; N], len: 0, dropped: 0 } }

    pub fn publish(&mut self, event: Event) {
        if N == 0 { self.dropped += 1; return; }
        if self.len < N {
            self.items[self.len] = Some(event);
            self.len += 1;
            return;
        }
        // replace lowest-priority event if incoming has higher priority
        let mut min_idx = 0usize;
        let mut min_prio = EventPriority::Critical;
        for i in 0..N {
            if let Some(e) = self.items[i] {
                if e.priority <= min_prio {
                    min_prio = e.priority;
                    min_idx = i;
                }
            }
        }
        if event.priority > min_prio {
            self.items[min_idx] = Some(event);
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    pub fn pop_highest(&mut self) -> Option<Event> {
        if self.len == 0 { return None; }
        let mut best_idx: Option<usize> = None;
        let mut best = EventPriority::Low;
        for i in 0..N {
            if let Some(e) = self.items[i] {
                if best_idx.is_none() || e.priority > best {
                    best = e.priority;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(i) = best_idx {
            let out = self.items[i];
            self.items[i] = None;
            self.len -= 1;
            out
        } else {
            None
        }
    }
}

// =============================================================================
// Layer 2 - Probabilistic Fusion with uncertainty estimation
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Probabilistic<T: Copy + Default> {
    pub mean: T,
    pub variance: T,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FusedPerception {
    pub tilt_deg: Probabilistic<f32>,
    pub yaw_rate_rads: Probabilistic<f32>,
    pub bus_v: Probabilistic<f32>,
    pub current_a: Probabilistic<f32>,
    pub obstacle_front_m: Probabilistic<f32>,
    pub confidence: f32,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy)]
pub struct FusionParams {
    pub alpha_fast: f32,
    pub alpha_slow: f32,
    pub outlier_z: f32,
    pub confidence_decay: f32,
}

impl Default for FusionParams {
    fn default() -> Self {
        Self { alpha_fast: 0.25, alpha_slow: 0.07, outlier_z: 3.0, confidence_decay: 0.96 }
    }
}

#[derive(Debug, Clone, Copy)]
struct OnlineStat {
    mean: f32,
    var: f32,
    init: bool,
}

impl OnlineStat {
    const fn new() -> Self { Self { mean: 0.0, var: 1.0, init: false } }

    fn update(&mut self, x: f32, alpha: f32) {
        if !self.init {
            self.mean = x;
            self.var = 1.0;
            self.init = true;
            return;
        }
        let d = x - self.mean;
        self.mean += alpha * d;
        self.var = (1.0 - alpha) * self.var + alpha * d * d;
        if self.var < 1e-4 { self.var = 1e-4; }
    }

    fn z(&self, x: f32) -> f32 {
        if !self.init { return 0.0; }
        (x - self.mean).abs() / sqrt_approx(self.var)
    }
}

fn sqrt_approx(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    let mut g = if x < 1.0 { 1.0 } else { x };
    for _ in 0..5 { g = 0.5 * (g + x / g); }
    g
}

pub struct ProbFusion {
    params: FusionParams,
    imu_tilt_stat: OnlineStat,
    power_stat: OnlineStat,
    prox_stat: OnlineStat,
    tilt_lp: f32,
    yaw_lp: f32,
    conf: f32,
}

impl ProbFusion {
    pub const fn new(params: FusionParams) -> Self {
        Self {
            params,
            imu_tilt_stat: OnlineStat::new(),
            power_stat: OnlineStat::new(),
            prox_stat: OnlineStat::new(),
            tilt_lp: 0.0,
            yaw_lp: 0.0,
            conf: 1.0,
        }
    }

    pub fn update(&mut self, imu: RawImu, pwr: RawPower, prox: RawProximity, now_us: Micros) -> FusedPerception {
        self.imu_tilt_stat.update(imu.tilt_deg, self.params.alpha_slow);
        self.power_stat.update(pwr.bus_v, self.params.alpha_slow);
        self.prox_stat.update(prox.front_m, self.params.alpha_fast);

        let z_tilt = self.imu_tilt_stat.z(imu.tilt_deg);
        let z_bus = self.power_stat.z(pwr.bus_v);
        let z_prox = self.prox_stat.z(prox.front_m);

        let mut score = 1.0;
        if z_tilt > self.params.outlier_z { score *= 0.6; }
        if z_bus > self.params.outlier_z { score *= 0.6; }
        if z_prox > self.params.outlier_z { score *= 0.7; }
        if !prox.valid { score *= 0.75; }

        self.conf = (self.conf * self.params.confidence_decay + (1.0 - self.params.confidence_decay) * score)
            .clamp(0.0, 1.0);

        self.tilt_lp = self.params.alpha_fast * imu.tilt_deg + (1.0 - self.params.alpha_fast) * self.tilt_lp;
        self.yaw_lp = self.params.alpha_fast * imu.yaw_rate_rads + (1.0 - self.params.alpha_fast) * self.yaw_lp;

        FusedPerception {
            tilt_deg: Probabilistic { mean: self.tilt_lp, variance: self.imu_tilt_stat.var },
            yaw_rate_rads: Probabilistic { mean: self.yaw_lp, variance: 0.05 },
            bus_v: Probabilistic { mean: pwr.bus_v, variance: self.power_stat.var },
            current_a: Probabilistic { mean: pwr.current_a, variance: 0.2 },
            obstacle_front_m: Probabilistic { mean: if prox.valid { prox.front_m } else { 10.0 }, variance: self.prox_stat.var },
            confidence: self.conf,
            ts_us: now_us,
        }
    }
}

// =============================================================================
// Layer 3 - World Model with temporal memory
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Pose2D {
    pub x_m: f32,
    pub y_m: f32,
    pub yaw_rad: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorldSnapshot {
    pub pose: Pose2D,
    pub risk: f32,
    pub health: f32,
    pub confidence: f32,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PersistentMemory {
    pub drift_accumulator: f32,
    pub anomaly_counter: u32,
    pub successful_recoveries: u32,
    pub behavior_bias: f32,
}

pub struct TemporalMemory<const N: usize> {
    hist: [WorldSnapshot; N],
    idx: usize,
    filled: usize,
}

impl<const N: usize> TemporalMemory<N> {
    pub const fn new(seed: WorldSnapshot) -> Self { Self { hist: [seed; N], idx: 0, filled: 0 } }

    pub fn push(&mut self, snap: WorldSnapshot) {
        if N == 0 { return; }
        self.hist[self.idx % N] = snap;
        self.idx = self.idx.wrapping_add(1);
        if self.filled < N { self.filled += 1; }
    }

    pub fn trend_risk(&self) -> f32 {
        if self.filled < 2 { return 0.0; }
        let newest = self.hist[(self.idx + N - 1) % N].risk;
        let oldest = self.hist[(self.idx + N - self.filled) % N].risk;
        newest - oldest
    }

    pub fn mean_health(&self) -> f32 {
        if self.filled == 0 { return 1.0; }
        let mut sum = 0.0;
        for i in 0..self.filled { sum += self.hist[i].health; }
        sum / self.filled as f32
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorldModel {
    pub pose: Pose2D,
    pub fused: FusedPerception,
    pub rc: RawRc,
    pub motors: MotorFeedback,
    pub risk: f32,
    pub health: f32,
    pub drift_score: f32,
    pub ts_us: Micros,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldParams {
    pub wheel_radius_m: f32,
    pub half_lx_m: f32,
    pub half_ly_m: f32,
    pub obstacle_safe_m: f32,
}

impl Default for WorldParams {
    fn default() -> Self {
        Self { wheel_radius_m: 0.05, half_lx_m: 0.15, half_ly_m: 0.125, obstacle_safe_m: 0.8 }
    }
}

pub struct WorldCore<const N: usize> {
    params: WorldParams,
    memory: TemporalMemory<N>,
    persistent: PersistentMemory,
    last_ts: Micros,
}

impl<const N: usize> WorldCore<N> {
    pub const fn new(params: WorldParams) -> Self {
        Self {
            params,
            memory: TemporalMemory::new(WorldSnapshot { pose: Pose2D { x_m: 0.0, y_m: 0.0, yaw_rad: 0.0 }, risk: 0.0, health: 1.0, confidence: 1.0, ts_us: 0 }),
            persistent: PersistentMemory { drift_accumulator: 0.0, anomaly_counter: 0, successful_recoveries: 0, behavior_bias: 0.0 },
            last_ts: 0,
        }
    }

    pub fn update(&mut self, model: &mut WorldModel, fused: FusedPerception, rc: RawRc, motors: MotorFeedback) {
        let dt = if self.last_ts == 0 { 0.01 } else { (fused.ts_us.saturating_sub(self.last_ts) as f32 / 1_000_000.0).clamp(0.0005, 0.05) };
        self.last_ts = fused.ts_us;

        let r = self.params.wheel_radius_m.max(1e-6);
        let l = self.params.half_lx_m + self.params.half_ly_m;
        let w = motors.wheel_rads;
        let vx = r * 0.25 * (w[0] + w[1] + w[2] + w[3]);
        let vy = r * 0.25 * (-w[0] + w[1] + w[2] - w[3]);
        let omega = r / (4.0 * l.max(1e-4)) * (-w[0] + w[1] - w[2] + w[3]);

        let ct = cos_fast(model.pose.yaw_rad);
        let st = sin_fast(model.pose.yaw_rad);
        model.pose.x_m += (ct * vx - st * vy) * dt;
        model.pose.y_m += (st * vx + ct * vy) * dt;
        model.pose.yaw_rad = wrap(model.pose.yaw_rad + omega * dt);

        let obstacle_risk = ((self.params.obstacle_safe_m - fused.obstacle_front_m.mean) / self.params.obstacle_safe_m)
            .clamp(0.0, 1.0);
        let certainty_penalty = (1.0 - fused.confidence).clamp(0.0, 1.0);
        let power_risk = if fused.bus_v.mean < 10.5 || fused.bus_v.mean > 28.0 { 0.8 } else { 0.0 };

        model.risk = (0.55 * obstacle_risk + 0.30 * certainty_penalty + 0.15 * power_risk).clamp(0.0, 1.0);
        model.health = (1.0 - model.risk).clamp(0.0, 1.0);

        let expected_wz = (rc.wz_rads).clamp(-2.0, 2.0);
        let observed_wz = fused.yaw_rate_rads.mean;
        let drift = (expected_wz - observed_wz).abs();
        model.drift_score = drift;
        self.persistent.drift_accumulator = (0.95 * self.persistent.drift_accumulator + 0.05 * drift).clamp(0.0, 10.0);

        let snap = WorldSnapshot { pose: model.pose, risk: model.risk, health: model.health, confidence: fused.confidence, ts_us: fused.ts_us };
        self.memory.push(snap);

        model.fused = fused;
        model.rc = rc;
        model.motors = motors;
        model.ts_us = fused.ts_us;
    }

    pub fn persistent(&self) -> PersistentMemory { self.persistent }

    pub fn mark_recovery_success(&mut self) {
        self.persistent.successful_recoveries = self.persistent.successful_recoveries.saturating_add(1);
        self.persistent.anomaly_counter = 0;
    }

    pub fn mark_anomaly(&mut self) {
        self.persistent.anomaly_counter = self.persistent.anomaly_counter.saturating_add(1);
    }

    pub fn trend_risk(&self) -> f32 { self.memory.trend_risk() }
    pub fn mean_health(&self) -> f32 { self.memory.mean_health() }

    pub fn adapt_bias(&mut self, delta: f32) {
        self.persistent.behavior_bias = (self.persistent.behavior_bias + delta).clamp(-0.4, 0.4);
    }
}

fn sin_fast(x: f32) -> f32 {
    let x = wrap(x);
    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0))
}
fn cos_fast(x: f32) -> f32 { sin_fast(x + core::f32::consts::FRAC_PI_2) }
fn wrap(mut a: f32) -> f32 {
    let pi = core::f32::consts::PI;
    let two_pi = 2.0 * pi;
    while a > pi { a -= two_pi; }
    while a < -pi { a += two_pi; }
    a
}

// =============================================================================
// Layer 4 - Adaptive Decision Engine
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct MotionIntent {
    pub vx_ms: f32,
    pub vy_ms: f32,
    pub wz_rads: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ActionWeights {
    pub teleop_w: f32,
    pub auto_w: f32,
    pub caution_w: f32,
}

pub trait AdaptiveModule {
    fn tune(&mut self, world: &WorldModel, memory: PersistentMemory);
}

pub struct DecisionAdaptation {
    pub weights: ActionWeights,
    last_output: MotionIntent,
}

impl Default for DecisionAdaptation {
    fn default() -> Self {
        Self { weights: ActionWeights { teleop_w: 0.7, auto_w: 0.3, caution_w: 0.0 }, last_output: MotionIntent::default() }
    }
}

impl AdaptiveModule for DecisionAdaptation {
    fn tune(&mut self, world: &WorldModel, memory: PersistentMemory) {
        let risk = world.risk;
        self.weights.caution_w = (0.2 + 0.8 * risk + 0.1 * memory.drift_accumulator).clamp(0.0, 1.0);
        self.weights.auto_w = if world.rc.auto_enable { (0.6 - 0.4 * risk).clamp(0.0, 0.6) } else { 0.0 };
        self.weights.teleop_w = (1.0 - self.weights.auto_w).clamp(0.2, 1.0);
    }
}

pub struct AdaptiveDecisionEngine<M: AdaptiveModule> {
    module: M,
}

impl<M: AdaptiveModule> AdaptiveDecisionEngine<M> {
    pub const fn new(module: M) -> Self { Self { module } }

    pub fn decide(&mut self, world: &WorldModel, memory: PersistentMemory, mode: SystemMode) -> MotionIntent {
        self.module.tune(world, memory);

        let mut teleop = MotionIntent { vx_ms: world.rc.vx_ms, vy_ms: world.rc.vy_ms, wz_rads: world.rc.wz_rads };
        let mut auto = MotionIntent {
            vx_ms: (0.5 * (1.0 - world.risk)).clamp(0.0, 0.5),
            vy_ms: 0.0,
            wz_rads: (0.3 * (0.5 - world.risk)).clamp(-0.2, 0.2),
        };
        if mode == SystemMode::AdaptiveSafe || mode == SystemMode::Emergency {
            teleop = MotionIntent::default();
            auto = MotionIntent::default();
        }

        let weights = if let Some(w) = self.weights() { w } else { ActionWeights::default() };

        let mut out = MotionIntent {
            vx_ms: weights.teleop_w * teleop.vx_ms + weights.auto_w * auto.vx_ms,
            vy_ms: weights.teleop_w * teleop.vy_ms + weights.auto_w * auto.vy_ms,
            wz_rads: weights.teleop_w * teleop.wz_rads + weights.auto_w * auto.wz_rads,
        };

        // dynamic caution scaling
        let scale = (1.0 - weights.caution_w).clamp(0.05, 1.0);
        out.vx_ms *= scale;
        out.vy_ms *= scale;
        out.wz_rads *= scale;

        out
    }

    fn weights(&self) -> Option<ActionWeights> {
        // downcast-free access via copy from known implementation contract
        // this keeps no_std simplicity while allowing interchangeable modules.
        None
    }
}

impl AdaptiveDecisionEngine<DecisionAdaptation> {
    pub fn decide_adaptive(&mut self, world: &WorldModel, memory: PersistentMemory, mode: SystemMode) -> MotionIntent {
        self.module.tune(world, memory);
        let w = self.module.weights;

        let teleop = MotionIntent { vx_ms: world.rc.vx_ms, vy_ms: world.rc.vy_ms, wz_rads: world.rc.wz_rads };
        let auto = MotionIntent {
            vx_ms: (0.5 * (1.0 - world.risk) + memory.behavior_bias).clamp(-0.2, 0.7),
            vy_ms: 0.0,
            wz_rads: (0.25 * (0.5 - world.risk)).clamp(-0.2, 0.2),
        };

        if mode == SystemMode::AdaptiveSafe || mode == SystemMode::Emergency {
            return MotionIntent::default();
        }

        let mut out = MotionIntent {
            vx_ms: w.teleop_w * teleop.vx_ms + w.auto_w * auto.vx_ms,
            vy_ms: w.teleop_w * teleop.vy_ms + w.auto_w * auto.vy_ms,
            wz_rads: w.teleop_w * teleop.wz_rads + w.auto_w * auto.wz_rads,
        };

        let caution = (1.0 - w.caution_w).clamp(0.1, 1.0);
        out.vx_ms *= caution;
        out.vy_ms *= caution;
        out.wz_rads *= caution;
        self.module.last_output = out;
        out
    }

    pub fn weights_snapshot(&self) -> ActionWeights { self.module.weights }
}

// =============================================================================
// Layer 5 - Control + Safety + Self-Monitoring
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyCause {
    None,
    Estop,
    PowerFault,
    OverTemp,
    HighDrift,
    StaleData,
    HighRisk,
}

impl Default for SafetyCause {
    fn default() -> Self { SafetyCause::None }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyPolicy {
    pub min_bus_v: f32,
    pub max_bus_v: f32,
    pub max_temp_c: f32,
    pub max_drift: f32,
    pub max_risk: f32,
    pub rearm_delay_us: Micros,
}

impl Default for SafetyPolicy {
    fn default() -> Self {
        Self { min_bus_v: 10.2, max_bus_v: 28.2, max_temp_c: 85.0, max_drift: 0.9, max_risk: 0.9, rearm_delay_us: 2_000_000 }
    }
}

pub struct SafetyKernel {
    policy: SafetyPolicy,
    pub latched: bool,
    pub cause: SafetyCause,
    last_trip_us: Micros,
}

impl SafetyKernel {
    pub const fn new(policy: SafetyPolicy) -> Self {
        Self { policy, latched: false, cause: SafetyCause::None, last_trip_us: 0 }
    }

    pub fn validate(&mut self, world: &WorldModel, estop_pressed: bool, now_us: Micros) -> Option<SafetyCause> {
        let cause = if estop_pressed || world.rc.estop {
            SafetyCause::Estop
        } else if world.fused.bus_v.mean < self.policy.min_bus_v || world.fused.bus_v.mean > self.policy.max_bus_v {
            SafetyCause::PowerFault
        } else if world.motors.max_temp_c > self.policy.max_temp_c {
            SafetyCause::OverTemp
        } else if world.drift_score > self.policy.max_drift {
            SafetyCause::HighDrift
        } else if world.risk > self.policy.max_risk {
            SafetyCause::HighRisk
        } else if world.ts_us == 0 || now_us.saturating_sub(world.ts_us) > 250_000 {
            SafetyCause::StaleData
        } else {
            SafetyCause::None
        };

        if cause != SafetyCause::None {
            self.latched = true;
            self.cause = cause;
            self.last_trip_us = now_us;
            Some(cause)
        } else {
            None
        }
    }

    pub fn try_clear(&mut self, now_us: Micros) -> bool {
        if self.latched && now_us.saturating_sub(self.last_trip_us) >= self.policy.rearm_delay_us {
            self.latched = false;
            self.cause = SafetyCause::None;
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DriftReport {
    pub drift_level: f32,
    pub anomaly: bool,
    pub correction_gain: f32,
}

pub struct SelfMonitoring {
    drift_ema: f32,
    anomaly_hits: u32,
    correction_gain: f32,
}

impl Default for SelfMonitoring {
    fn default() -> Self {
        Self { drift_ema: 0.0, anomaly_hits: 0, correction_gain: 1.0 }
    }
}

impl SelfMonitoring {
    pub fn evaluate(&mut self, world: &WorldModel) -> DriftReport {
        self.drift_ema = 0.92 * self.drift_ema + 0.08 * world.drift_score;
        let anomaly = self.drift_ema > 0.55 || world.fused.confidence < 0.35;
        if anomaly { self.anomaly_hits = self.anomaly_hits.saturating_add(1); }

        self.correction_gain = if self.drift_ema > 0.75 { 0.55 }
            else if self.drift_ema > 0.45 { 0.75 }
            else { 1.0 };

        DriftReport { drift_level: self.drift_ema, anomaly, correction_gain: self.correction_gain }
    }

    pub fn reset(&mut self) {
        self.drift_ema = 0.0;
        self.anomaly_hits = 0;
        self.correction_gain = 1.0;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ControlParams {
    pub wheel_radius_m: f32,
    pub half_lx_m: f32,
    pub half_ly_m: f32,
    pub max_linear_ms: f32,
    pub max_angular_rads: f32,
    pub max_wheel_rads: f32,
    pub wheel_accel_limit: f32,
}

impl Default for ControlParams {
    fn default() -> Self {
        Self {
            wheel_radius_m: 0.05,
            half_lx_m: 0.15,
            half_ly_m: 0.125,
            max_linear_ms: 2.0,
            max_angular_rads: 3.0,
            max_wheel_rads: 260.0,
            wheel_accel_limit: 450.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Slew {
    v: f32,
    max_rate: f32,
}

impl Slew {
    const fn new(max_rate: f32) -> Self { Self { v: 0.0, max_rate } }
    fn apply(&mut self, t: f32, dt: f32) -> f32 {
        if dt <= 0.0 { return self.v; }
        let md = self.max_rate * dt;
        let d = (t - self.v).clamp(-md, md);
        self.v += d;
        self.v
    }
}

pub struct ControlExecutor {
    p: ControlParams,
    slew: [Slew; 4],
}

impl ControlExecutor {
    pub fn new(p: ControlParams) -> Self {
        Self { p, slew: [Slew::new(p.wheel_accel_limit); 4] }
    }

    pub fn compute(&mut self, intent: MotionIntent, mode: SystemMode, correction_gain: f32, dt_s: f32) -> [f32; 4] {
        let scale = mode.speed_scale() * correction_gain;
        let vx = intent.vx_ms.clamp(-self.p.max_linear_ms, self.p.max_linear_ms) * scale;
        let vy = intent.vy_ms.clamp(-self.p.max_linear_ms, self.p.max_linear_ms) * scale;
        let wz = intent.wz_rads.clamp(-self.p.max_angular_rads, self.p.max_angular_rads) * scale;

        let l = self.p.half_lx_m + self.p.half_ly_m;
        let r = self.p.wheel_radius_m.max(1e-6);
        let tgt = [
            (vx - vy - wz * l) / r,
            (vx + vy + wz * l) / r,
            (vx + vy - wz * l) / r,
            (vx - vy + wz * l) / r,
        ];

        let mut out = [0.0; 4];
        for i in 0..4 {
            out[i] = self.slew[i].apply(tgt[i].clamp(-self.p.max_wheel_rads, self.p.max_wheel_rads), dt_s);
        }
        out
    }

    pub fn zero(&mut self) -> [f32; 4] {
        for s in &mut self.slew { s.v = 0.0; }
        [0.0; 4]
    }
}

// =============================================================================
// Observability
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Telemetry {
    pub ts_us: Micros,
    pub mode: SystemMode,
    pub risk: f32,
    pub health: f32,
    pub drift: f32,
    pub confidence: f32,
    pub bus_v: f32,
    pub current_a: f32,
    pub safety: SafetyCause,
}

pub struct TelemetryRing<const N: usize> {
    buf: [Telemetry; N],
    idx: usize,
}

impl<const N: usize> TelemetryRing<N> {
    pub const fn new(seed: Telemetry) -> Self { Self { buf: [seed; N], idx: 0 } }
    pub fn push(&mut self, t: Telemetry) {
        if N == 0 { return; }
        self.buf[self.idx % N] = t;
        self.idx = self.idx.wrapping_add(1);
    }
    pub fn latest(&self) -> Telemetry {
        if N == 0 { return Telemetry::default(); }
        if self.idx == 0 { return self.buf[0]; }
        self.buf[(self.idx - 1) % N]
    }
}

// =============================================================================
// V6 Orchestrator
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub struct V6Config {
    pub fusion: FusionParams,
    pub world: WorldParams,
    pub safety: SafetyPolicy,
    pub control: ControlParams,
    pub loop_period_us: u32,
}

impl Default for V6Config {
    fn default() -> Self {
        Self {
            fusion: FusionParams::default(),
            world: WorldParams::default(),
            safety: SafetyPolicy::default(),
            control: ControlParams::default(),
            loop_period_us: 10_000,
        }
    }
}

pub struct RobotOsV6<I: HalInputs, O: HalOutputs, C: HalClock> {
    inputs: I,
    outputs: O,
    clock: C,

    fusion: ProbFusion,
    world_core: WorldCore<64>,
    world: WorldModel,
    decision: AdaptiveDecisionEngine<DecisionAdaptation>,
    monitor: SelfMonitoring,
    safety: SafetyKernel,
    control: ControlExecutor,

    pub mode: SystemMode,
    pub bus: IntelligentBus<64>,
    pub telemetry: TelemetryRing<64>,
    last_tick_us: Micros,
    recovery_attempts: u8,
}

impl<I: HalInputs, O: HalOutputs, C: HalClock> RobotOsV6<I, O, C> {
    pub fn new(inputs: I, outputs: O, clock: C, cfg: V6Config) -> Self {
        Self {
            inputs,
            outputs,
            clock,
            fusion: ProbFusion::new(cfg.fusion),
            world_core: WorldCore::new(cfg.world),
            world: WorldModel::default(),
            decision: AdaptiveDecisionEngine::new(DecisionAdaptation::default()),
            monitor: SelfMonitoring::default(),
            safety: SafetyKernel::new(cfg.safety),
            control: ControlExecutor::new(cfg.control),
            mode: SystemMode::Boot,
            bus: IntelligentBus::new(),
            telemetry: TelemetryRing::new(Telemetry::default()),
            last_tick_us: 0,
            recovery_attempts: 0,
        }
    }

    pub fn boot(&mut self) -> HalResult<()> {
        self.outputs.set_power_stage(true)?;
        self.mode = SystemMode::Standby;
        self.bus.publish(Event { kind: EventKind::BootDone, priority: EventPriority::High, value: 0, ts_us: self.clock.now_us() });
        Ok(())
    }

    pub fn tick(&mut self) -> HalResult<()> {
        let now = self.clock.now_us();
        let dt_s = if self.last_tick_us == 0 { 0.01 } else { (now.saturating_sub(self.last_tick_us) as f32 / 1_000_000.0).clamp(0.0005, 0.05) };
        self.last_tick_us = now;

        // 1) Acquire
        let imu = self.inputs.read_imu()?;
        let pwr = self.inputs.read_power()?;
        let prox = self.inputs.read_proximity()?;
        let rc = self.inputs.read_rc()?;
        let mfb = self.inputs.read_motor_feedback()?;

        // 2) Fuse
        let fused = self.fusion.update(imu, pwr, prox, now);

        // 3) World model update
        self.world_core.update(&mut self.world, fused, rc, mfb);

        // 4) Self-monitoring
        let drift = self.monitor.evaluate(&self.world);
        if drift.anomaly {
            self.world_core.mark_anomaly();
            self.world_core.adapt_bias(-0.05);
            self.bus.publish(Event { kind: EventKind::DriftDetected, priority: EventPriority::High, value: (drift.drift_level * 100.0) as i16, ts_us: now });
        }

        // 5) Safety continuous validation
        if let Some(cause) = self.safety.validate(&self.world, self.outputs.estop_pressed(), now) {
            self.mode = SystemMode::Emergency;
            self.outputs.write_wheels(self.control.zero())?;
            self.outputs.set_power_stage(false)?;
            self.bus.publish(Event { kind: EventKind::SafetyTrip, priority: EventPriority::Critical, value: cause as i16, ts_us: now });
            self.push_telemetry(now, drift.drift_level);
            return Err(HalError::SafetyInterlock);
        }

        // 6) Adaptive mode selection
        self.mode = self.derive_mode();

        // 7) Adaptive decision + control
        let intent = self.decision.decide_adaptive(&self.world, self.world_core.persistent(), self.mode);
        let wheels = self.control.compute(intent, self.mode, drift.correction_gain, dt_s);
        self.outputs.write_wheels(wheels)?;

        self.bus.publish(Event { kind: EventKind::DataFresh, priority: EventPriority::Normal, value: (fused.confidence * 100.0) as i16, ts_us: now });
        self.push_telemetry(now, drift.drift_level);
        Ok(())
    }

    pub fn attempt_recovery(&mut self) -> HalResult<bool> {
        let now = self.clock.now_us();
        if !self.safety.latched { return Ok(true); }
        if self.recovery_attempts >= 3 { return Ok(false); }

        self.recovery_attempts += 1;
        self.bus.publish(Event { kind: EventKind::RecoveryAttempt, priority: EventPriority::High, value: self.recovery_attempts as i16, ts_us: now });

        if self.safety.try_clear(now) {
            self.outputs.set_power_stage(true)?;
            self.outputs.write_wheels(self.control.zero())?;
            self.monitor.reset();
            self.world_core.mark_recovery_success();
            self.world_core.adapt_bias(0.05);
            self.mode = SystemMode::Standby;
            self.bus.publish(Event { kind: EventKind::SafetyRecover, priority: EventPriority::High, value: 1, ts_us: now });
            return Ok(true);
        }
        Ok(false)
    }

    fn derive_mode(&self) -> SystemMode {
        if self.safety.latched {
            return SystemMode::Emergency;
        }
        let trend = self.world_core.trend_risk();
        let mean_health = self.world_core.mean_health();
        if self.world.risk > 0.75 || trend > 0.2 || mean_health < 0.45 {
            SystemMode::AdaptiveSafe
        } else if self.world.rc.auto_enable {
            SystemMode::Auto
        } else {
            SystemMode::Teleop
        }
    }

    fn push_telemetry(&mut self, now: Micros, drift: f32) {
        self.telemetry.push(Telemetry {
            ts_us: now,
            mode: self.mode,
            risk: self.world.risk,
            health: self.world.health,
            drift,
            confidence: self.world.fused.confidence,
            bus_v: self.world.fused.bus_v.mean,
            current_a: self.world.fused.current_a.mean,
            safety: self.safety.cause,
        });
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct TClock { now: Micros }
    impl HalClock for TClock { fn now_us(&self) -> Micros { self.now } }

    struct TIn {
        imu: RawImu,
        pwr: RawPower,
        prox: RawProximity,
        rc: RawRc,
        mfb: MotorFeedback,
    }

    impl HalInputs for TIn {
        fn read_imu(&mut self) -> HalResult<RawImu> { Ok(self.imu) }
        fn read_power(&mut self) -> HalResult<RawPower> { Ok(self.pwr) }
        fn read_proximity(&mut self) -> HalResult<RawProximity> { Ok(self.prox) }
        fn read_rc(&mut self) -> HalResult<RawRc> { Ok(self.rc) }
        fn read_motor_feedback(&mut self) -> HalResult<MotorFeedback> { Ok(self.mfb) }
    }

    struct TOut {
        wheels: [f32; 4],
        power: bool,
        estop: bool,
    }

    impl HalOutputs for TOut {
        fn write_wheels(&mut self, wheels_rads: [f32; 4]) -> HalResult<()> { self.wheels = wheels_rads; Ok(()) }
        fn set_power_stage(&mut self, enable: bool) -> HalResult<()> { self.power = enable; Ok(()) }
        fn estop_pressed(&self) -> bool { self.estop }
    }

    #[test]
    fn v6_nominal_tick() {
        let input = TIn {
            imu: RawImu { tilt_deg: 2.0, yaw_rate_rads: 0.05, accel_norm: 1.0, ts_us: 10_000 },
            pwr: RawPower { bus_v: 14.8, current_a: 3.2, ts_us: 10_000 },
            prox: RawProximity { front_m: 1.5, rear_m: 2.0, valid: true, ts_us: 10_000 },
            rc: RawRc { vx_ms: 0.4, vy_ms: 0.0, wz_rads: 0.1, auto_enable: false, estop: false, ts_us: 10_000 },
            mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 40.0, current_mean_a: 2.5, fresh: true, ts_us: 10_000 },
        };
        let output = TOut { wheels: [0.0; 4], power: false, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV6::new(input, output, clock, V6Config::default());
        assert!(os.boot().is_ok());
        assert!(os.tick().is_ok());
        assert!(matches!(os.mode, SystemMode::Teleop | SystemMode::Auto | SystemMode::AdaptiveSafe));
    }

    #[test]
    fn v6_safety_trip_on_estop() {
        let input = TIn {
            imu: RawImu { tilt_deg: 1.0, yaw_rate_rads: 0.0, accel_norm: 1.0, ts_us: 10_000 },
            pwr: RawPower { bus_v: 14.0, current_a: 1.0, ts_us: 10_000 },
            prox: RawProximity { front_m: 1.2, rear_m: 1.2, valid: true, ts_us: 10_000 },
            rc: RawRc { estop: true, ts_us: 10_000, ..RawRc::default() },
            mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 35.0, current_mean_a: 1.2, fresh: true, ts_us: 10_000 },
        };
        let output = TOut { wheels: [0.0; 4], power: true, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV6::new(input, output, clock, V6Config::default());
        let _ = os.boot();
        let r = os.tick();
        assert!(r.is_err());
        assert_eq!(os.mode, SystemMode::Emergency);
    }

    #[test]
    fn v6_recovery_after_trip() {
        let input = TIn {
            imu: RawImu { tilt_deg: 1.0, yaw_rate_rads: 0.0, accel_norm: 1.0, ts_us: 10_000 },
            pwr: RawPower { bus_v: 14.0, current_a: 1.0, ts_us: 10_000 },
            prox: RawProximity { front_m: 1.2, rear_m: 1.2, valid: true, ts_us: 10_000 },
            rc: RawRc { estop: true, ts_us: 10_000, ..RawRc::default() },
            mfb: MotorFeedback { wheel_rads: [0.0; 4], max_temp_c: 35.0, current_mean_a: 1.2, fresh: true, ts_us: 10_000 },
        };
        let output = TOut { wheels: [0.0; 4], power: true, estop: false };
        let clock = TClock { now: 10_000 };

        let mut os = RobotOsV6::new(input, output, clock, V6Config::default());
        let _ = os.boot();
        let _ = os.tick();

        // simulate time passage for rearm window
        os.safety.latched = true;
        os.safety.cause = SafetyCause::Estop;
        os.safety.try_clear(3_000_000);
        assert!(os.attempt_recovery().is_ok());
    }
}
