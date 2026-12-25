"""Receive-side timing monitor for decoded, single-vehicle logs. Host times in ms."""
from statistics import median
class Monitor:
    def __init__(self, floor_ms=100., hold_ms=750., multiplier=1.75):
        if min(floor_ms,hold_ms,multiplier)<0: raise ValueError("negative setting")
        self.floor=floor_ms
        self.hold=hold_ms
        self.multiplier=multiplier
        self.prefix=[]
        self.last=None
        self.until=-1.
        self.limit=None
        self.latest=-1.
    def advance(self,t):
        if t<self.latest: raise ValueError("out of order")
        self.latest=t
        if self.limit is None and t>=2000:
            if len(self.prefix)<6: raise ValueError("insufficient prefix")
            H=median(y-x for x,y in zip(self.prefix,self.prefix[1:]))
            if H<=0: raise ValueError("nonpositive period")
            self.limit=max(self.floor,self.multiplier*H)
            self.prefix.clear()
    def position(self,t):
        self.advance(t)
        if t<2000:self.prefix.append(t)
        elif t-self.last>self.limit:self.until=t+self.hold
        self.last=t
    def tick(self,t):
        self.advance(t)
        if self.limit is None:return None
        return t-self.last>self.limit or t<self.until
