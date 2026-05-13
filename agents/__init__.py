from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent
from agents.uhm import UHMAgent
from agents.dtd import DTDAgent
from agents.mbtd import MBTDAgent
from agents.ghm import GHMAgent

agents = dict(
    fql=FQLAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
    uhm=UHMAgent,
    dtd=DTDAgent,
    mbtd=MBTDAgent,
    ghm=GHMAgent,
)
