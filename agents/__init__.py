from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent
from agents.tdft import TDFTAgent
from agents.uhm import UHMAgent
from agents.uhm_1 import UHM1Agent
from agents.rebrac_1 import ReBRAC1Agent

agents = dict(
    fql=FQLAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
    tdft=TDFTAgent,
    uhm=UHMAgent,
    uhm_1=UHM1Agent,
    rebrac_1=ReBRAC1Agent,
)
