import math
import numpy as np
from fpv.car import RealCar, THROTTLE_STOP
from fpv.governor import SpeedGovernor


def test_sigma_delta_pwm_delivers_exact_fractional_throttle_average():
    car = RealCar(dry_run=True, min_power=15, power=18)
    # speed=50% -> raw = 16.5 steps -> must alternate 16 and 17 with exact mean 16.5
    steps = [car.send(50, 50)[10] - THROTTLE_STOP for _ in range(20)]
    assert set(steps) == {16, 17}
    assert np.mean(steps) == 16.5

    # step_offset = -1.25 from raw 18.0 -> 16.75 -> 3x 17 and 1x 16 per 4 packets
    car2 = RealCar(dry_run=True, min_power=15, power=20)
    steps2 = [car2.send(50, 60, step_offset=-1.25)[10] - THROTTLE_STOP for _ in range(40)]
    assert abs(np.mean(steps2) - 16.75) < 0.05

    # Stop packet always resets and sends exact THROTTLE_STOP
    assert car2.send(50, 0, step_offset=1.0)[10] == THROTTLE_STOP


def test_governor_cuts_throttle_on_hot_battery_and_boosts_when_stalled():
    gov = SpeedGovernor(target_yaw_dps=34.0, delay=0.70)
    # Simulate 2.5 s of full right turn at 70 deg/s (2x too fast, like car_20261227_144123)
    for i in range(65):
        t = i * 0.04
        gov.record_command(100.0, 60.0, t)
        off = gov.update_from_omega(70.0, t, 0.04)
    assert gov.step_offset < -1.0 and off < -1.8

    # Simulate 2.5 s of stalled car turning at 4 deg/s (like car_20261227_141726)
    gov2 = SpeedGovernor(target_yaw_dps=26.0, delay=0.70)
    for i in range(65):
        t = i * 0.04
        gov2.record_command(0.0, 60.0, t)
        gov2.update_from_omega(4.0, t, 0.04)
    assert gov2.step_offset > 0.6


def test_governor_leaves_well_tuned_car_alone_in_deadband():
    gov = SpeedGovernor(target_yaw_dps=34.0, delay=0.70)
    for i in range(75):
        t = i * 0.04
        gov.record_command(100.0, 60.0, t)
        off = gov.update_from_omega(34.0, t, 0.04)
    assert abs(gov.step_offset) < 1e-6 and abs(off) < 1e-6


def test_governor_sheds_positive_windup_immediately_on_breakaway():
    gov = SpeedGovernor(target_yaw_dps=24.0, delay=0.70)
    for i in range(100):
        t = i * 0.04
        gov.record_command(90.0, 60.0, t)
        gov.update_from_omega(5.0, t, 0.04)
    assert gov.step_offset > 1.0
    # Sudden stiction breakaway to 50 deg/s (>1.5x target) must dump positive windup immediately
    off = gov.update_from_omega(50.0, 4.04, 0.04)
    assert gov.step_offset <= 0.35 and off < 0.0


def test_turn_boost_compensates_front_tire_drag_without_affecting_straight_or_stop():
    car = RealCar(dry_run=True, min_power=15, power=17, turn_boost=0.6)
    s_straight = np.mean([car.send(50, 80)[10] - THROTTLE_STOP for _ in range(40)])
    s_turn = np.mean([car.send(100, 80)[10] - THROTTLE_STOP for _ in range(40)])
    assert abs(s_straight - 16.6) < 0.05
    assert abs(s_turn - 17.2) < 0.05
    # When SpeedGovernor is actively braking (step_offset <= -1.0), turn_boost fades out so it doesn't fight braking
    s_turn_brake = np.mean([car.send(100, 80, step_offset=-1.2)[10] - THROTTLE_STOP for _ in range(40)])
    assert abs(s_turn_brake - 15.4) < 0.05
    assert car.send(100, 0)[10] == THROTTLE_STOP


def test_governor_ground_speed_cruise_regulates_straights_and_ripples():
    gov = SpeedGovernor(target_yaw_dps=24.0, delay=0.70, target_speed_cms=11.0)
    # Car driving STRAIGHT (wheel=50) but stalled on an uphill ripple at 2 cm/s -> must boost!
    for i in range(60):
        t = i * 0.04
        gov.record_command(50.0, 80.0, t)
        gov.update_from_motion(0.0, 2.0, t, 0.04)
    assert gov.step_offset > 0.5
    # Car crests ripple and surges to 22 cm/s (>1.75x target) -> must shed windup and brake immediately!
    off = gov.update_from_motion(0.0, 22.0, 2.44, 0.04)
    assert gov.step_offset <= 0.35 and off < 0.0
    # Steady flat straight at 16 cm/s (too fast) -> trims step_offset down cleanly
    gov2 = SpeedGovernor(target_yaw_dps=24.0, delay=0.70, target_speed_cms=11.0)
    for i in range(60):
        t = i * 0.04
        gov2.record_command(50.0, 80.0, t)
        gov2.update_from_motion(0.0, 16.0, t, 0.04)
    assert gov2.step_offset < -0.25


def test_governor_cruise_mode_prevents_stall_windup_and_turn_slingshot():
    # During t=0 launch spin-up (delay + 0.35 s), governor must NOT fire a false +0.3st dragster boost
    gov_start = SpeedGovernor(target_yaw_dps=36.0, delay=0.68, target_speed_cms=13.5)
    for i in range(25):
        t = i * 0.04
        gov_start.record_command(50.0, 85.0, t)
        assert gov_start.update_from_motion(0.0, 0.0, t, 0.04) == 0.0

    # Sustained overspeed brakes firmly (handles fresh battery) yet stays bounded above -2.6
    gov = SpeedGovernor(target_yaw_dps=26.0, delay=0.78, target_speed_cms=11.5)
    for i in range(150):
        t = i * 0.04
        gov.record_command(50.0, 80.0, t)
        off = gov.update_from_motion(0.0, 26.0, t, 0.04)
    assert gov.step_offset >= -2.2 and off >= -2.6

    # In a clean 20+ deg/s corner where bird's-eye Sobel-Y reads low (4 cm/s), governor must NEVER boost > 0
    gov2 = SpeedGovernor(target_yaw_dps=26.0, delay=0.72, target_speed_cms=13.0)
    for i in range(100):
        t = i * 0.04
        gov2.record_command(85.0, 80.0, t)
        off2 = gov2.update_from_motion(20.0, 4.0, t, 0.04)
    assert gov2.step_offset == 0.0 and off2 == 0.0

    # If a fast straight drove step_offset negative (-1.2), entering a slow corner releases it back toward 0 (never > 0)
    gov.step_offset = -1.2
    for i in range(150, 220):
        t = i * 0.04
        gov.record_command(90.0, 85.0, t)
        gov.update_from_motion(20.0, 4.0, t, 0.04)
    assert -0.5 < gov.step_offset <= 0.0


def test_governor_pace_hint_pre_brakes_and_respects_overspeed_cut():
    gov = SpeedGovernor(target_yaw_dps=36.0, delay=0.68, target_speed_cms=13.5)
    # Warm up past launch grace at steady 13.5 cm/s cruise
    for i in range(40):
        t = i * 0.04
        gov.record_command(50.0, 85.0, t)
        gov.update_from_motion(0.0, 13.5, t, 0.04)
    # Upcoming hairpin pre-brake (pace_hint=0.0, pace_alpha=1.0) must immediately cut throttle without deadband lag
    off_brk = gov.update_from_motion(0.0, 13.5, 1.64, 0.04, pace_hint=0.0, pace_alpha=1.0)
    assert off_brk <= -0.45

    # Full straight pace_hint=1.0 while overspeeding (24 cm/s) must still apply emergency braking (suppress +ff)
    off_over = gov.update_from_motion(0.0, 24.0, 1.68, 0.04, pace_hint=1.0, pace_alpha=1.0)
    assert off_over < -0.50


def test_governor_uses_configured_turn_radius_for_corner_arc_speed():
    # At 45 deg/s (0.785 rad/s): with R=22 cm, arc speed = 17.3 cm/s (>1.16*13.5 -> brakes!).
    # With real white-board turn_radius=14.0 cm, arc speed = 11.0 cm/s (clean cruise -> no false brake!).
    gov_big = SpeedGovernor(target_yaw_dps=40.0, delay=0.68, target_speed_cms=13.5, turn_radius=22.0)
    gov_real = SpeedGovernor(target_yaw_dps=40.0, delay=0.68, target_speed_cms=13.5, turn_radius=14.0)
    off_big = gov_big.update_from_motion(45.0, 6.0, 1.0, 0.04)
    off_real = gov_real.update_from_motion(45.0, 6.0, 1.0, 0.04)
    assert off_big < -0.05
    assert off_real == 0.0


def test_governor_pace_hint_delivers_wide_straight_to_corner_throttle_swing():
    gov = SpeedGovernor(target_yaw_dps=40.0, delay=0.65, target_speed_cms=18.0, turn_radius=14.0)
    for i in range(40):
        t = i * 0.04
        gov.record_command(50.0, 80.0, t)
        gov.update_from_motion(0.0, 18.0, t, 0.04)
    off_brk = gov.update_from_motion(0.0, 18.0, 1.64, 0.04, pace_hint=0.0, pace_alpha=1.0)
    off_boost = gov.update_from_motion(0.0, 18.0, 1.68, 0.04, pace_hint=1.0, pace_alpha=1.0)
    assert off_brk <= -0.90
    assert off_boost >= 0.75
    assert (off_boost - off_brk) >= 1.65


def test_governor_powers_through_slow_turn_on_sagging_battery():
    gov = SpeedGovernor(target_yaw_dps=68.0, delay=0.70, target_speed_cms=22.0, turn_radius=18.0)
    # Car crawling through a full-lock turn at 18 deg/s & 6 cm/s (far below 68 deg/s target)
    for i in range(90):
        t = i * 0.04
        gov.record_command(100.0, 80.0, t)
        off = gov.update_from_motion(18.0, 6.0, t, 0.04)
    assert gov.step_offset >= 1.0 and off >= 1.10
