from founder import *
def support(w):
    out=solve((1,)*8,2,0,2,w,w,True,False)[0]
    return out[:2]
def border(a,b):
    if a==b:return [a]
    slope=(a[0]-b[0])/(b[1]-a[1])
    c=support(slope)
    if c[0]+slope*c[1]==a[0]+slope*a[1]:return [a,b]
    return border(a,c)[:-1]+border(c,b)
vertices=border(support(0),support('ownerfirst'))
print(json.dumps([[str(x),str(y)] for x,y in vertices],indent=1))
