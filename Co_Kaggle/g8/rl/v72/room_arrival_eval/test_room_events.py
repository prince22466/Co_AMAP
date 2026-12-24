import unittest
from datetime import datetime, timedelta, timezone
import numpy as np
from room_events import detect_room_events, summarize_events
from forecast_eval import score_forecast_events

def times(n):
    d=datetime(2026,1,1,tzinfo=timezone.utc)
    return [(d+timedelta(minutes=5*i)).isoformat() for i in range(n)]

class RoomEvents(unittest.TestCase):
    def test_meeting_room_inside_occupied_building(self):
        y=np.zeros((36,2));y[:,0]=1;y[12:,1]=1;e,left=detect_room_events(y,times(len(y)));self.assertEqual(left,1);self.assertEqual(e,[dict(t=12,room=1,vacant_ticks=12,kind='long',cohort='within_occupied_building')])
    def test_same_day_reopening_and_independent_building_opening(self):
        y=np.zeros((55,2));y[12:15,0]=1;y[27:35,0]=1;y[12:35,1]=1;e,_=detect_room_events(y,times(len(y)));self.assertEqual([x['cohort'] for x in e],['building_after_vacancy','building_after_vacancy','same_day_reopening'])
    def test_short_and_left_censored(self):
        y=np.zeros((30,1));y[4:6]=1;y[8:10]=1;y[22:]=1;e,_=detect_room_events(y,times(len(y)));self.assertEqual([x['kind'] for x in e],['left_censored','short','long'])
    def test_noncontiguous_rejected(self):
        t=times(20);t[10]=t[11];self.assertRaises(ValueError,detect_room_events,np.zeros((20,1)),t)
    def test_occupied_ticks_only_and_censored_hour(self):
        y=np.zeros((20,1));y[12:14]=1;y[17:]=1;e,left=detect_room_events(y,times(len(y)));x={'count_action':y,'applied':np.ones_like(y,bool),'projected':np.ones_like(y,bool),'room_supported':np.ones_like(y,bool),'p_vacant_action':np.full_like(y,.9),'modeled_zone_airflow_m3s':np.ones_like(y)};z={**x,'modeled_zone_airflow_m3s':np.zeros_like(y)};q=summarize_events(x,z,e,left)['long_events'];self.assertEqual(q['events'],1);self.assertEqual(q['first_hour_censored'],1);self.assertEqual(q['occupied_room_ticks'],5);self.assertEqual(q['v72_widened_and_reduced_airflow_occupied_ticks'],5)
    def test_forecast_5m_alignment_and_recovery(self):
        y=np.zeros((36,1));y[12:]=1;p=np.zeros_like(y);p[12,0]=.9;s=np.ones_like(y,bool);rec=np.full_like(y,10.);q=score_forecast_events(y,times(len(y)),p,s,rec,horizon_minutes=5,threshold=.5);self.assertEqual(q['matched_events'],1);self.assertEqual(q['late'],1);self.assertEqual(q['matched_recovery_exceeds_horizon'],1);self.assertEqual(q['recovery_slack_median_minutes'],-5.)
    def test_timely_horizon_and_duplicate_spells(self):
        y=np.zeros((50,1));y[20:]=1;p=np.zeros_like(y);p[12:14,0]=.9;p[16,0]=.8;s=np.ones_like(y,bool);rec=np.full_like(y,40.);q=score_forecast_events(y,times(len(y)),p,s,rec,horizon_minutes=60,threshold=.5);self.assertEqual(q['events'],1);self.assertEqual(q['timely'],1);self.assertEqual(q['duplicate_alert_spells'],1);self.assertEqual(q['false_alert_spells'],0);self.assertEqual(q['duplicate_alert_minutes'],5);self.assertEqual(q['recovery_slack_min_minutes'],5.)
    def test_unmatched_and_tail_censoring(self):
        y=np.zeros((40,1));p=np.zeros_like(y);p[5,0]=p[38,0]=1;s=np.ones_like(y,bool);rec=np.zeros_like(y);q=score_forecast_events(y,times(len(y)),p,s,rec,horizon_minutes=30,threshold=.5);self.assertEqual(q['false_alert_spells'],1);self.assertEqual(q['right_censored_alert_spells'],1);self.assertIsNone(q['event_recall'])
    def test_recovery_unknown_not_timely(self):
        y=np.zeros((36,1));y[12:]=1;p=np.zeros_like(y);p[10,0]=1;s=np.ones_like(y,bool);rec=np.full_like(y,np.nan);q=score_forecast_events(y,times(len(y)),p,s,rec,horizon_minutes=15,threshold=.5);self.assertEqual(q['matched_recovery_unknown'],1);self.assertEqual(q['timely'],0);self.assertIsNone(q['recovery_slack_median_minutes'])
    def test_unsupported_no_alert(self):
        y=np.zeros((36,1));y[12:]=1;p=np.ones_like(y);s=np.zeros_like(y,bool);q=score_forecast_events(y,times(len(y)),p,s,np.zeros_like(y),horizon_minutes=15,threshold=.5);self.assertEqual(q['missed_events'],1);self.assertEqual(q['alert_spells'],0);self.assertIsNone(q['brier'])
    def test_invalid_probability(self):
        y=np.zeros((20,1));self.assertRaises(ValueError,score_forecast_events,y,times(len(y)),np.full_like(y,2.),np.ones_like(y,bool),np.zeros_like(y),horizon_minutes=15,threshold=.5)
if __name__=='__main__':unittest.main()
