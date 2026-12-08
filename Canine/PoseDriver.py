import sys
import os
sys.path.append(os.path.dirname(__file__))

import ServoDriver as SD
import ServoController as SC
import asyncio

class PoseDriver():
    
    Front_Left_Pin = 0
    Front_Right_Pin = 1
    Rear_Left_Pin = 2
    Rear_Right_Pin = 3
    Head_Pin = 4

    Front_Left_Offset = 0 # Subtract off to be at 0 maybe 0?
    Front_Right_Offset = 44
    Rear_Left_Offset = -30
    Rear_Right_Offset = -18
    Head_Offset = -6

    Default_Angle_Delay = 0.5 # Seconds
 
    def __init__(self, ServoAnglePublisher, Simulated, Verbose):
        self.servos = {}
        self.Verbose = Verbose

        #Name, ServoType, GPIO_PIN, Offset, IsFlipped, Verbose
        self.servos["FrontLeft"] = SC.ServoController("FrontLeft", "Leg", self.Front_Left_Pin, self.Front_Left_Offset, True, Simulated, Verbose)
        self.servos["FrontRight"] = SC.ServoController("FrontRight", "Leg", self.Front_Right_Pin, self.Front_Right_Offset, False, Simulated, Verbose)
        self.servos["RearLeft"] = SC.ServoController("RearLeft", "Leg", self.Rear_Left_Pin, self.Rear_Left_Offset, True, Simulated, Verbose)
        self.servos["RearRight"] = SC.ServoController("RearRight", "Leg", self.Rear_Right_Pin, self.Rear_Right_Offset, False, Simulated, Verbose)
        self.servos["Head"] = SC.ServoController("Head", "Head", self.Head_Pin, self.Head_Offset, True, Simulated, Verbose)
        self.ServoAnglePublisher = ServoAnglePublisher

    async def CanineMotor_Receiver(self, data):
        if data["Type"] == "Servo":
            await self._Process_ServoCommands(data)
        elif data["Type"] == "Pose":
            await self._Process_PoseCommands(data)
        else:
            print(f"PoseDriver: Invalid 'Type' in {data}") 

    def ServoLink(self):
        """None when every servo is simulated, else whether the servo board answers (12-08)."""
        if all(sc.servo.Simulated for sc in self.servos.values()):
            return None
        return SD.link_up()

    async def Link_Runner(self):
        """Keeps the servo board connected for the whole run: reconnects after a drop (12-08)."""
        if self.ServoLink() is not None:
            await SD.link_watch()

    async def MotorPositions_Runner(self):

        while True:
            # Broadcasts Angle Positions at 10 HZ. "Link" (12-08) drives the UI's SERVOS light:
            # None = simulated, True = board answering, False = lost and reconnecting.
            link = self.ServoLink()
            for name, servo in self.servos.items():
                await self.ServoAnglePublisher.publish({
                    "Name": name,
                    "Angle": servo.servo.Current_Angle,
                    "Link": link,
                })
            await asyncio.sleep(0.1)

    async def _Process_ServoCommands(self, data):
        try:
            name = data["Name"]
            data = data["Data"]
        except KeyError:
            print(f"PoseDriver: Missing 'Name' or 'Data' in {data}") 
            return

        if name not in self.servos:
            print(f"PoseDriver: Invalid 'Data' in {data}") 
            return

        await self.servos[name].servo_control_receiver("Fixed", data)

    async def _Process_PoseCommands(self, data):
        try: 
            data = data["Data"]
        except KeyError:
            print(f"PoseDriver: Missing 'Data' in {data}") 
            return
        
        if(data == "IdlePose"):
            await self._IdlePose_Command()
        elif(data == "AlertPose"):
            await self._AlertPose_Command()
        elif(data == "AggressivePose"):
            await self._AggressivePose_Command()
        elif(data == "WalkGait"):
            await self._WalkGait_Command()
        elif(data == "ExcitedGait"):
            await self._ExcitedGait_Command()
        elif(data == "AlertStep"):
            await self._AlertStep_Command()
        elif(data == "HeadScan"):
            await self._HeadScan_Command()
        else:
            print("Invalid pose received in ", data)

    # ------------------------------------------------------------------
    # Fixed Command Protocols
    # ------------------------------------------------------------------

    async def _IdlePose_Command(self):
        if(self.Verbose): print("PoseDriver: Activating IdlePose")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 0),
            self.servos["FrontRight"].servo_control_receiver("Fixed", 0),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 0),
            self.servos["RearRight"].servo_control_receiver("Fixed", 0),
            self.servos["Head"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

    async def _AlertPose_Command(self):
        if(self.Verbose): print("PoseDriver: Activating AlertPose")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 10),
            self.servos["FrontRight"].servo_control_receiver("Fixed", 10),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 15),
            self.servos["RearRight"].servo_control_receiver("Fixed", 15),
            self.servos["Head"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

    async def _AggressivePose_Command(self):
        if(self.Verbose): print("PoseDriver: Activating AggressivePose")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 30),
            self.servos["FrontRight"].servo_control_receiver("Fixed", 30),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 0),
            self.servos["RearRight"].servo_control_receiver("Fixed", 0),
            self.servos["Head"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

    # ------------------------------------------------------------------
    # Oscillation Command Protocols
    # ------------------------------------------------------------------
    
    async def _WalkGait_Command(self):
        
        # Motor Initialization
        if(self.Verbose): print("PoseDriver: Activating WalkGait Initialization")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 15),
            self.servos["FrontRight"].servo_control_receiver("Fixed", -15),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 15),
            self.servos["RearRight"].servo_control_receiver("Fixed", -15),
            asyncio.sleep(self.Default_Angle_Delay)
        )

        # Motor Oscillation
        if(self.Verbose): print("PoseDriver: Activating WalkGait Oscillation")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Oscillate", 25, -25, 2),
            self.servos["FrontRight"].servo_control_receiver("Oscillate", -25, 25, 2),
            self.servos["RearLeft"].servo_control_receiver("Oscillate", 25, -25, 2),
            self.servos["RearRight"].servo_control_receiver("Oscillate", -25, 25, 2),
            self.servos["Head"].servo_control_receiver("Random", -20, 20, 3),
        )

    async def _ExcitedGait_Command(self):
        
        # Motor Initialization
        if(self.Verbose): print("PoseDriver: Activating ExcitedGait Initialization")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 0),
            self.servos["FrontRight"].servo_control_receiver("Fixed", 0),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 0),
            self.servos["RearRight"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

        # Motor Oscillation
        if(self.Verbose): print("PoseDriver: Activating ExcitedGait Oscillation")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Oscillate", 38, -38, 1),
            self.servos["FrontRight"].servo_control_receiver("Oscillate", -38, 38, 1),
            self.servos["RearLeft"].servo_control_receiver("Oscillate", -38, 38, 1),
            self.servos["RearRight"].servo_control_receiver("Oscillate", 38, -38, 1),
            self.servos["Head"].servo_control_receiver("Random", -45, 45, 1),
        )

    async def _AlertStep_Command(self):
        
        # Motor Initialization
        if(self.Verbose): print("PoseDriver: Activating AlertStep Initialization")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Fixed", 0),
            self.servos["FrontRight"].servo_control_receiver("Fixed", 0),
            self.servos["RearLeft"].servo_control_receiver("Fixed", 0),
            self.servos["RearRight"].servo_control_receiver("Fixed", 0),
            self.servos["Head"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

        # Motor Oscillation
        if(self.Verbose): print("PoseDriver: Activating AlertStep Oscillation")
        await asyncio.gather(
            self.servos["FrontLeft"].servo_control_receiver("Oscillate", 20, -10, 3),
            self.servos["FrontRight"].servo_control_receiver("Oscillate", -10, 20, 3),
            self.servos["RearLeft"].servo_control_receiver("Oscillate", -10, 20, 3),
            self.servos["RearRight"].servo_control_receiver("Oscillate", 20, -10, 3),
            self.servos["Head"].servo_control_receiver("Oscillate", -40, 40, 5),
        )

    async def _HeadScan_Command(self):

        # Motor Initialization
        if(self.Verbose): print("PoseDriver: Activating HeadScan Initialization")
        await asyncio.gather(
            self.servos["Head"].servo_control_receiver("Fixed", 0),
            asyncio.sleep(self.Default_Angle_Delay)
        )

        # Motor Oscillation
        if(self.Verbose): print("PoseDriver: Activating HeadScan Oscillation")        
        await asyncio.gather(
            self.servos["Head"].servo_control_receiver("Oscillate", -60, 60, 4),
        )