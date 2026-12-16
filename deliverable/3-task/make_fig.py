"""第 3 樣的遊戲圖：真實遊戲截圖（figs/game_raw.png，跟 Bot 玩、第 2 步）加編號標註。
不做遮蓋，畫面保持原樣。"""
from PIL import Image, ImageDraw, ImageFont
import os
D=os.path.dirname(os.path.abspath(__file__))
im=Image.open(f'{D}/figs/game_raw.png').convert('RGB'); s=1.68
P=lambda x,y:(int(x*s),int(y*s))
d=ImageDraw.Draw(im)
f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',int(34*s))
ACC=(214,64,52)
def tag(n,x,y):
    r=int(26*s); cx,cy=P(x,y)
    d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=ACC,outline=(255,255,255),width=int(4*s))
    d.text((cx,cy),str(n),font=f,fill=(255,255,255),anchor='mm')
for n,(x,y) in enumerate([(960,250),(560,430),(1180,560),(880,400),(150,340),(1590,290),(1680,520)],1):
    tag(n,x,y)
im=im.crop((*P(50,190),*P(1990,1065)))
im=im.resize((im.width//2,im.height//2),Image.LANCZOS)
im.save(f'{D}/figs/game.png',optimize=True)
print(im.size)
