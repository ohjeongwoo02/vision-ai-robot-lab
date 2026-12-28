"""Offline tests. No camera/robot access, no writes to D5-D9."""
import time
import unittest
from unittest.mock import patch
import angles
import align_app as app

CFG=dict(target=37.5,tol=1.5,method="post")


class Tests(unittest.TestCase):
    def test_angles(self):
        self.assertEqual(angles.angle_error(-89,89),2)
        self.assertEqual(angles.angle_error(89,-89),-2)
        self.assertEqual(angles.angle_error(0,180),0)
        for yaw in range(-90,91,15):
            for target in [-180,-105,-17.5,0,37.5,90,180]:
                for mode in ("pre","post","auto"):
                    options=angles.combinations(yaw,dict(CFG,target=target,method=mode),-3.57,(-150,150))
                    self.assertTrue(options)
                    for o in options:
                        self.assertAlmostEqual(o["place"]-o["pick"],o["turn"])
                        self.assertAlmostEqual(angles.angle_error(yaw+o["turn"],target),0)
                        self.assertLessEqual(abs(o["turn"]),90)
                        if mode=="pre":
                            self.assertEqual(o["place"],-3.57)
                        if mode=="post":
                            self.assertEqual(o["pick"],-3.57)

    def test_ranges(self):
        for k,v in [("target",181),("target",float("nan")),("target",True),("tol",0),("method","other")]:
            with self.assertRaises(ValueError):
                angles.settings(dict(CFG,**{k:v}))

    def test_sample(self):
        s=app.sample_data()
        self.assertGreaterEqual(s["spread_ratio"],1.2)
        self.assertGreater(s["points"],1000)
        self.assertLessEqual(abs(s["yaw_base_deg"]),90)

    def test_verification(self):
        for yaw,placed,expect in [(39,"ok","ok"),(39.1,"ok","ng"),(37.5,"missing","unknown"),
                                  (None,"unsure","unknown")]:
            a=self.make_app()
            def capture(*_):
                if yaw is not None:
                    a.last_found=[{}]
                return dict(placed=placed)
            x,y=a._spot("eraser")
            a.measure=lambda _:dict(x_mm=x,y_mm=y,yaw_base_deg=yaw)
            with patch.object(app.d9.App,"execute",return_value=dict(ok=True,completed=True)) as execute, \
                 patch.object(app.d9.App,"check_placed",capture):
                state=a.action(self.body(a))
                self.assertEqual(state["result"],expect)
                self.assertEqual(state["status"],"uncertain" if expect=="unknown" else "done")
                a.action(self.body(a))
                self.assertEqual(execute.call_count,1)

    def make_app(self):
        a=app.Alignment()
        a.before={"yaw_base_deg":20}
        a.plan={"token":"unit"}
        a.status="plan"
        a.cfg=CFG
        a.deadline=time.monotonic()+60
        a.signature=app.fingerprint()
        a._wait_pose_problem=lambda:""
        a.save_event=lambda:None
        return a

    def body(self,a):
        return dict(CFG,revision=a.revision,action="move",token="unit",measured=a.tool,
                    confirm=True,estop_ok=True,clear=True)

    def test_rejected_moves(self):
        with patch.object(app.d9.App,"execute") as execute:
            for diff in [dict(target=90),dict(tol=2),dict(method="pre"),dict(token="old"),
                         dict(measured=-1),dict(estop_ok=False),dict(clear=False),dict(confirm=False),{}]:
                a=self.make_app()
                if not diff:
                    a.deadline=0
                response=a.action(dict(self.body(a),**diff))
                self.assertEqual(response["status"],"error")
                self.assertIsNone(response["plan"])
            execute.assert_not_called()


if __name__=="__main__":
    unittest.main()
