"""
rendering.py
============
Pygame live dashboard for the Portfolio Management Environment.
1280 × 720 px, 30 FPS, dark theme.

Panels:
  ┌─ Header: title + step counter ──────────────────────────────────────┐
  ├─ Metric cards (4): value · return · last reward · cumulative reward ─┤
  ├─ Portfolio value chart ──────┬─ Normalised price chart ─────────────┤
  ├─ Allocation bars ────────────┼─ Observation panel ──────────────────┤
  ├─ Action log (step|action|reward) ───────────────────────────────────┤
  └─ Footer: action key legend ─────────────────────────────────────────┘
"""

import sys
import pygame
import numpy as np

BG        = (15,  17,  26)
PANEL_BG  = (22,  26,  40)
BORDER    = (45,  52,  72)
WHITE     = (230, 232, 240)
MUTED     = (110, 118, 145)
AAPL_C    = (55,  138, 221)
MSFT_C    = (29,  158, 117)
GOOGL_C   = (127, 119, 221)
GREEN     = (72,  199, 116)
RED       = (226,  75,  74)
AMBER     = (239, 159,  39)
PURPLE    = (127, 119, 221)

ASSET_COLORS = [AAPL_C, MSFT_C, GOOGL_C]
ASSET_NAMES  = ["AAPL", "MSFT", "GOOGL"]
ACTION_LABELS = [
    "Buy AAPL", "Buy MSFT", "Buy GOOGL",
    "Sell AAPL", "Sell MSFT", "Sell GOOGL",
    "Rebalance", "Concentrate", "Hold"
]


class PortfolioRenderer:
    W, H, FPS = 1280, 720, 30

    def __init__(self, env):
        self.env        = env
        self.action_log = []
        pygame.init()
        pygame.display.set_caption("Portfolio Management — RL Agent")
        self.screen = pygame.display.set_mode((self.W, self.H))
        self.clock  = pygame.time.Clock()
        self.f_lg   = pygame.font.SysFont("monospace", 17, bold=True)
        self.f_md   = pygame.font.SysFont("monospace", 13)
        self.f_sm   = pygame.font.SysFont("monospace", 11)
        self.f_xs   = pygame.font.SysFont("monospace",  9)

    def render(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.close(); sys.exit()
        self.screen.fill(BG)
        self._header()
        self._metrics()
        self._port_chart()
        self._price_chart()
        self._weights()
        self._obs()
        self._log()
        self._footer()
        pygame.display.flip()
        self.clock.tick(self.FPS)

    def log_action(self, step, action, reward):
        tag = "G" if reward >= 0 else "R"
        lbl = ACTION_LABELS[action] if action < len(ACTION_LABELS) else str(action)
        self.action_log.insert(0, (step, lbl, round(reward, 5), tag))
        if len(self.action_log) > 14:
            self.action_log.pop()

    def close(self):
        pygame.quit()

    # panels 

    def _header(self):
        self.screen.blit(
            self.f_lg.render("Portfolio RL  |  AAPL · MSFT · GOOGL  |  Agent Dashboard", True, WHITE),
            (12, 6))
        self.screen.blit(
            self.f_sm.render(
                f"Step {self.env.current_step}   "
                f"Episode length {len(self.env.value_history)}   "
                f"Actions: {self.env.action_space.n}", True, MUTED),
            (12, 26))
        pygame.draw.line(self.screen, BORDER, (0, 44), (self.W, 44), 1)

    def _metrics(self):
        pv   = self.env.portfolio_value
        ret  = (pv / self.env.INITIAL_CAPITAL - 1) * 100
        lr   = self.env.reward_history[-1] if self.env.reward_history else 0.0
        cr   = sum(self.env.reward_history) if self.env.reward_history else 0.0
        data = [
            ("Portfolio",     f"${pv:,.2f}",    GREEN if pv >= self.env.INITIAL_CAPITAL else RED),
            ("Total return",  f"{ret:+.2f}%",   GREEN if ret >= 0 else RED),
            ("Last reward",   f"{lr:+.5f}",     GREEN if lr >= 0 else RED),
            ("Cum. reward",   f"{cr:+.4f}",     GREEN if cr >= 0 else RED),
        ]
        bw, bh, x0, y0, gap = 200, 52, 12, 48, 8
        for i, (lbl, val, col) in enumerate(data):
            x = x0 + i*(bw+gap)
            pygame.draw.rect(self.screen, PANEL_BG, (x,y0,bw,bh), border_radius=6)
            pygame.draw.rect(self.screen, BORDER,   (x,y0,bw,bh), 1, border_radius=6)
            self.screen.blit(self.f_xs.render(lbl, True, MUTED), (x+8, y0+6))
            self.screen.blit(self.f_md.render(val, True, col),   (x+8, y0+24))
        # mini alloc bar
        mx = x0 + 4*(bw+gap)
        self._mini_alloc(mx, y0, self.W-mx-12, bh)

    def _mini_alloc(self, x, y, w, h):
        pygame.draw.rect(self.screen, PANEL_BG, (x,y,w,h), border_radius=6)
        pygame.draw.rect(self.screen, BORDER,   (x,y,w,h), 1, border_radius=6)
        self.screen.blit(self.f_xs.render("Allocation", True, MUTED), (x+8, y+5))
        bx, bw2, by, bh2 = x+8, w-16, y+22, 10
        cur = bx
        for wt, col in zip(self.env.weights, ASSET_COLORS):
            seg = int(bw2 * float(wt))
            pygame.draw.rect(self.screen, col, (cur, by, max(2,seg), bh2), border_radius=3)
            cur += seg
        for i, (n, col) in enumerate(zip(ASSET_NAMES, ASSET_COLORS)):
            lx = x+8+i*90
            pygame.draw.rect(self.screen, col, (lx, y+h-14, 7, 7), border_radius=2)
            self.screen.blit(self.f_xs.render(f"{n} {float(self.env.weights[i])*100:.0f}%", True, WHITE), (lx+9, y+h-15))

    def _port_chart(self):
        x,y,w,h = 12,106,590,190
        self._panel(x,y,w,h,"Portfolio value  ($)")
        hist = self.env.value_history
        if len(hist)<2: return
        col = GREEN if hist[-1]>=self.env.INITIAL_CAPITAL else RED
        self._chart(hist, x+8,y+20,w-16,h-28, color=col,
                    baseline=self.env.INITIAL_CAPITAL,
                    fmt_y=lambda v: f"${v/1000:.1f}k")

    def _price_chart(self):
        x,y,w,h = 608,106,660,190
        self._panel(x,y,w,h,"Asset prices  (normalised)")
        t     = min(self.env.current_step, len(self.env.price_data)-1)
        start = max(0, t-100)
        base  = self.env.price_data[max(0,start-1)]
        for i, col in enumerate(ASSET_COLORS):
            raw = self.env.price_data[start:t+1, i]
            ser = (raw/(base[i]+1e-8)).tolist()
            if len(ser)>=2:
                self._chart(ser, x+8,y+20,w-16,h-28, color=col,
                            fmt_y=lambda v:f"{v:.2f}", draw_grid=(i==0))
        for i,(n,c) in enumerate(zip(ASSET_NAMES, ASSET_COLORS)):
            pygame.draw.rect(self.screen, c, (x+8+i*78, y+h-12, 7,7), border_radius=2)
            self.screen.blit(self.f_xs.render(n,True,WHITE),(x+17+i*78, y+h-13))

    def _weights(self):
        x,y,w,h = 12,302,590,108
        self._panel(x,y,w,h,"Asset allocation  (%)")
        bx, bw2 = x+56, w-68
        for i,(n,c) in enumerate(zip(ASSET_NAMES, ASSET_COLORS)):
            by  = y+26+i*26
            wt  = float(self.env.weights[i])
            seg = int(bw2*wt)
            pygame.draw.rect(self.screen, BORDER, (bx,by,bw2,18), border_radius=4)
            pygame.draw.rect(self.screen, c,      (bx,by,max(4,seg),18), border_radius=4)
            self.screen.blit(self.f_sm.render(n,True,WHITE),(x+8,by+2))
            self.screen.blit(self.f_xs.render(f"{wt*100:.1f}%",True,c),(bx+seg+5,by+4))

    def _obs(self):
        x,y,w,h = 608,302,660,108
        self._panel(x,y,w,h,"Observation space  (live)")
        t = min(self.env.current_step, len(self.env.price_data)-1)
        prices = self.env.price_data[t]
        t1 = max(0,t-1)
        rets = (prices-self.env.price_data[t1])/(self.env.price_data[t1]+1e-8)
        t5 = max(0,t-5)
        mom  = (prices-self.env.price_data[t5])/(self.env.price_data[t5]+1e-8)
        half = w//2
        for i,(n,c) in enumerate(zip(ASSET_NAMES,ASSET_COLORS)):
            ry = y+26+i*24
            self.screen.blit(self.f_sm.render(f"{n}  ${prices[i]:.2f}", True, c),(x+8,ry))
            rc = GREEN if rets[i]>=0 else RED
            mc = GREEN if mom[i]>=0 else RED
            self.screen.blit(self.f_sm.render(f"1d {rets[i]*100:+.2f}%  5d {mom[i]*100:+.2f}%", True, rc),(x+half,ry))

    def _log(self):
        x,y,w,h = 12,416,1256,270
        self._panel(x,y,w,h,"Action log")
        cw = w//3
        for ci,hdr in enumerate(["Step","Action","Reward"]):
            self.screen.blit(self.f_sm.render(hdr,True,MUTED),(x+10+ci*cw,y+20))
        pygame.draw.line(self.screen,BORDER,(x+6,y+36),(x+w-6,y+36),1)
        for ri,(st,ac,rw,tag) in enumerate(self.action_log[:14]):
            ry  = y+42+ri*15
            rc  = GREEN if tag=="G" else RED
            self.screen.blit(self.f_xs.render(str(st),True,MUTED),(x+10,ry))
            self.screen.blit(self.f_xs.render(ac,True,WHITE),(x+10+cw,ry))
            self.screen.blit(self.f_xs.render(f"{rw:+.5f}",True,rc),(x+10+cw*2,ry))

    def _footer(self):
        pygame.draw.line(self.screen,BORDER,(0,self.H-16),(self.W,self.H-16),1)
        acts = "  |  ".join(f"[{i}]{a}" for i,a in enumerate(ACTION_LABELS))
        self.screen.blit(self.f_xs.render(acts,True,MUTED),(8,self.H-11))

    # primitives 

    def _panel(self, x, y, w, h, title):
        pygame.draw.rect(self.screen, PANEL_BG, (x,y,w,h), border_radius=6)
        pygame.draw.rect(self.screen, BORDER,   (x,y,w,h), 1, border_radius=6)
        self.screen.blit(self.f_xs.render(title,True,MUTED),(x+8,y+5))

    def _chart(self, data, x, y, w, h, color,
               baseline=None, fmt_y=None, draw_grid=True):
        if len(data)<2: return
        mn,mx = min(data),max(data)
        rng   = mx-mn if mx!=mn else 1.0
        def py(v): return y+int(h-((v-mn)/rng)*h)
        if draw_grid:
            for t in [0.25,0.5,0.75,1.0]:
                gy = y+int(h*(1-t))
                pygame.draw.line(self.screen,BORDER,(x,gy),(x+w,gy),1)
                if fmt_y:
                    self.screen.blit(
                        self.f_xs.render(fmt_y(mn+t*rng),True,MUTED),
                        (x+w-38,gy-10))
        if baseline is not None and mn<=baseline<=mx:
            pygame.draw.line(self.screen,AMBER,(x,py(baseline)),(x+w,py(baseline)),1)
        pts = [(x+int((i/(len(data)-1))*w), py(v)) for i,v in enumerate(data)]
        if len(pts)>=2:
            pygame.draw.lines(self.screen,color,False,pts,2)
        if pts:
            pygame.draw.circle(self.screen,color,pts[-1],4)