"""SteelVision: painel de inspeção de superfície de chapas de aço com IA."""
import base64
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from model import DefectNet  # noqa: E402
from synth import CLASSES, NOMES, SIZE, gerar  # noqa: E402

st.set_page_config(page_title="SteelVision | Inspeção de superfície", page_icon="🔩", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Saira:wdth,wght@75..125,300..800&family=Manrope:wght@400;500;600;700&display=swap');
:root{
  --forge:#0A0D12; --mill:#121923; --plate:#1B2430; --edge:#2A3646;
  --cold:#8FA3B8; --weld:#F2F6FA; --scan:#35E0FF; --heat:#FF6A2B; --ok:#3DDC97;
}
html, body, [class*="css"], .stApp {font-family:'Manrope',system-ui,sans-serif;}
.stApp{
  background:
    radial-gradient(1100px 500px at 78% -8%, rgba(53,224,255,.10), transparent 60%),
    radial-gradient(900px 520px at -10% 8%, rgba(255,106,43,.08), transparent 55%),
    linear-gradient(rgba(143,163,184,.045) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(143,163,184,.045) 1px, transparent 1px) 0 0/44px 44px,
    var(--forge);
  color:var(--weld);
}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"]{visibility:hidden;}
.block-container{max-width:1240px; padding-top:1.6rem; padding-bottom:4rem;}
h1,h2,h3,h4{font-family:'Saira',sans-serif !important; letter-spacing:.01em; color:var(--weld);}
p, li, label, span, div{color:inherit;}

/* ---------- marca ---------- */
.brand{display:flex; align-items:flex-end; justify-content:space-between; gap:24px; flex-wrap:wrap; margin-bottom:14px;}
.brand h1{font-size:clamp(44px,7vw,84px); line-height:.9; margin:0; font-weight:800; font-stretch:112%;
  background:linear-gradient(100deg,#F2F6FA 0%,#9FB2C6 38%,#F2F6FA 52%,#7F93A8 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent; padding-bottom:6px;}
.brand .sub{max-width:430px; color:var(--cold); font-size:15px; line-height:1.55; margin:0 0 8px;}
.live{display:inline-flex; align-items:center; gap:8px; font-family:'Saira',sans-serif; font-size:13px; color:var(--cold);
  border:1px solid var(--edge); padding:5px 12px; border-radius:99px; background:rgba(18,25,35,.7);}
.live i{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 0 rgba(61,220,151,.7);animation:pulse 2s infinite;}
@keyframes pulse{70%{box-shadow:0 0 0 9px rgba(61,220,151,0);}100%{box-shadow:0 0 0 0 rgba(61,220,151,0);}}

/* ---------- indicadores ---------- */
.kpis{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:14px 0 26px;}
.kpi{position:relative; padding:16px 18px 14px; background:linear-gradient(180deg,rgba(27,36,48,.85),rgba(18,25,35,.85));
  border:1px solid var(--edge); border-radius:6px; overflow:hidden;}
.kpi:before{content:""; position:absolute; left:0; top:0; width:3px; height:100%; background:var(--scan);}
.kpi.heat:before{background:var(--heat);}
.kpi b{display:block; font-family:'Saira',sans-serif; font-size:34px; font-weight:700; line-height:1.05; color:var(--weld);}
.kpi small{color:var(--cold); font-size:12.5px;}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr);}}

/* ---------- abas ---------- */
[data-baseweb="tab-list"]{gap:6px; border-bottom:1px solid var(--edge);}
button[data-baseweb="tab"]{font-family:'Saira',sans-serif; font-size:16px; font-weight:600; color:var(--cold); background:transparent; padding:10px 18px;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--weld);}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--scan),var(--heat)) !important; height:3px !important;}
[data-baseweb="tab-border"]{display:none;}

/* ---------- controles ---------- */
[data-baseweb="select"]>div, [data-baseweb="input"]>div, .stNumberInput input{background:var(--mill) !important; border-color:var(--edge) !important; color:var(--weld) !important;}
.stButton>button[kind="primary"]{background:linear-gradient(100deg,#1ec8e8,#35E0FF); color:#04141a; border:0; font-family:'Saira',sans-serif;
  font-weight:700; font-size:16px; padding:.6rem 1.4rem; border-radius:4px; box-shadow:0 0 22px rgba(53,224,255,.35); transition:transform .15s, box-shadow .15s;}
.stButton>button[kind="primary"]:hover{transform:translateY(-1px); box-shadow:0 0 34px rgba(53,224,255,.55); color:#04141a;}
.stButton>button[kind="primary"]:focus-visible, button[data-baseweb="tab"]:focus-visible{outline:2px solid var(--heat); outline-offset:2px;}
[data-testid="stSlider"] [role="slider"]{background:var(--scan) !important;}

/* ---------- moldura de varredura ---------- */
.scan{position:relative; display:inline-block; width:100%; line-height:0; background:#000; border:1px solid var(--edge); border-radius:4px; overflow:hidden;}
.scan img{width:100%; image-rendering:pixelated; display:block;}
.scan .laser{position:absolute; top:0; bottom:0; width:2px; left:0; background:var(--scan); box-shadow:0 0 18px 4px rgba(53,224,255,.7), -40px 0 60px 10px rgba(53,224,255,.18);
  animation:sweep 1.5s cubic-bezier(.6,.05,.3,1) 1 forwards;}
@keyframes sweep{0%{left:0;opacity:1}92%{opacity:1}100%{left:100%;opacity:0}}
.scan .c{position:absolute; width:18px; height:18px; border:2px solid var(--scan); opacity:.9;}
.scan .tl{left:8px;top:8px;border-right:0;border-bottom:0}.scan .tr{right:8px;top:8px;border-left:0;border-bottom:0}
.scan .bl{left:8px;bottom:8px;border-right:0;border-top:0}.scan .br{right:8px;bottom:8px;border-left:0;border-top:0}
.scan.bad .c{border-color:var(--heat);}
.cap{margin:8px 0 0; color:var(--cold); font-size:12.5px;}

/* ---------- veredito ---------- */
.verdict{display:grid; grid-template-columns:130px 1fr; gap:22px; align-items:center; padding:18px 22px; margin:18px 0 8px;
  border:1px solid var(--edge); border-radius:6px; background:linear-gradient(100deg,rgba(27,36,48,.9),rgba(18,25,35,.9));}
.verdict.bad{border-color:rgba(255,106,43,.55); box-shadow:0 0 40px rgba(255,106,43,.12) inset;}
.verdict.ok{border-color:rgba(61,220,151,.4);}
.ring{width:120px; height:120px; transform:rotate(-90deg);}
.ring circle{fill:none; stroke-width:9;}
.ring .bg{stroke:var(--edge);} .ring .fg{stroke-linecap:round; stroke-dasharray:276.5; stroke-dashoffset:276.5; animation:fill 1.1s ease-out .2s forwards;}
@keyframes fill{to{stroke-dashoffset:var(--off);}}
.ringwrap{position:relative; width:120px; height:120px;}
.ringwrap span{position:absolute; inset:0; display:grid; place-items:center; font-family:'Saira',sans-serif; font-weight:700; font-size:22px;}
.verdict h3{margin:0 0 4px; font-size:30px; font-weight:700;}
.verdict.bad h3{color:var(--heat);} .verdict.ok h3{color:var(--ok);}
.verdict p{margin:0; color:var(--cold); font-size:14.5px; line-height:1.55;}
@media(max-width:700px){.verdict{grid-template-columns:1fr;}}

/* ---------- barras ---------- */
.bars{display:grid; gap:9px; margin-top:6px;}
.bar{display:grid; grid-template-columns:150px 1fr 56px; gap:12px; align-items:center; font-size:13.5px; color:var(--cold);}
.bar .t{height:8px; background:var(--plate); border-radius:4px; overflow:hidden;}
.bar .t i{display:block; height:100%; width:0; background:var(--cold); border-radius:4px; animation:grow .9s cubic-bezier(.2,.7,.2,1) forwards;}
.bar.top .t i{background:linear-gradient(90deg,var(--scan),var(--heat));} .bar.top{color:var(--weld);}
.bar em{font-style:normal; text-align:right; font-family:'Saira',sans-serif;}
@keyframes grow{to{width:var(--w);}}

/* ---------- turnos ---------- */
.shifts{display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:10px 0 20px;}
.shift{padding:18px; border:1px solid var(--edge); border-radius:6px; background:rgba(18,25,35,.85);}
.shift.alert{border-color:var(--heat); animation:glow 1.8s ease-in-out infinite;}
@keyframes glow{50%{box-shadow:0 0 26px rgba(255,106,43,.35);}}
.shift h4{margin:0 0 6px; font-size:15px; font-weight:600; color:var(--cold);}
.shift b{font-family:'Saira',sans-serif; font-size:42px; font-weight:700; line-height:1;}
.shift .tag{display:inline-block; margin-left:8px; padding:2px 9px; border-radius:99px; font-size:12px; font-family:'Saira',sans-serif; font-weight:600;
  background:rgba(61,220,151,.14); color:var(--ok);}
.shift.alert .tag{background:rgba(255,106,43,.16); color:var(--heat);}
.shift small{display:block; margin-top:6px; color:var(--cold);}
@media(max-width:800px){.shifts{grid-template-columns:1fr;}}
.feed{display:flex; flex-wrap:wrap; gap:5px; margin:8px 0 4px;}
.feed img{width:44px; height:44px; image-rendering:pixelated; border:2px solid var(--edge); border-radius:3px;}
.feed img.d{border-color:var(--heat); box-shadow:0 0 10px rgba(255,106,43,.5);}
.feed img.f{border-color:var(--scan);}

/* ---------- matriz ---------- */
.cm{width:100%; border-collapse:separate; border-spacing:3px; font-size:13px; text-align:center;}
.cm th{color:var(--cold); font-weight:500; padding:6px 4px; font-size:12px;}
.cm th.r{text-align:right; padding-right:10px; white-space:nowrap;}
.cm td{padding:10px 4px; border-radius:3px; font-family:'Saira',sans-serif; font-weight:600;}
.panel{padding:18px 20px; border:1px solid var(--edge); border-radius:6px; background:rgba(18,25,35,.85);}
.note{margin-top:18px; padding:14px 18px; border-left:3px solid var(--heat); background:rgba(255,106,43,.07); color:var(--cold); font-size:14px; line-height:1.6; border-radius:0 4px 4px 0;}
.note b{color:var(--weld);}
.sec{font-family:'Saira',sans-serif; font-size:22px; font-weight:600; margin:22px 0 8px;}

/* =================== acabamento: profundidade, vidro e movimento =================== */
html, body, #root{background:#0A0D12;}
.stApp{
  background:
    linear-gradient(rgba(143,163,184,.035) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(143,163,184,.035) 1px, transparent 1px) 0 0/44px 44px;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"]{background:transparent !important;}
:focus-visible{outline:2px solid var(--scan) !important; outline-offset:3px; border-radius:4px;}

/* entrada escalonada: roda só no primeiro carregamento (o script marca html.sv-booted) */
@keyframes svIn{from{opacity:0; transform:translateY(16px);}to{opacity:1; transform:none;}}
html:not(.sv-booted) .brand{animation:svIn .9s cubic-bezier(.2,.7,.2,1) backwards;}
html:not(.sv-booted) .kpi{animation:svIn .8s cubic-bezier(.2,.7,.2,1) backwards;}
html:not(.sv-booted) .kpi:nth-child(1){animation-delay:.25s;} html:not(.sv-booted) .kpi:nth-child(2){animation-delay:.35s;}
html:not(.sv-booted) .kpi:nth-child(3){animation-delay:.45s;} html:not(.sv-booted) .kpi:nth-child(4){animation-delay:.55s;}
html:not(.sv-booted) [data-baseweb="tab-list"]{animation:svIn .8s cubic-bezier(.2,.7,.2,1) .7s backwards;}

/* título: respira devagar */
.brand h1{background-size:220% 100%; animation:shimmer 14s ease-in-out infinite alternate, breathe 7s ease-in-out infinite;}
@keyframes shimmer{from{background-position:0% 0;}to{background-position:100% 0;}}
@keyframes breathe{0%,100%{filter:drop-shadow(0 0 0 rgba(53,224,255,0));}50%{filter:drop-shadow(0 0 22px rgba(53,224,255,.30));}}

/* cartões: vidro, brilho que segue o mouse, inclinação leve nos indicadores */
.kpi, .shift, .panel, .verdict{backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px);}
.kpi{transform:perspective(900px) rotateX(var(--rx,0deg)) rotateY(var(--ry,0deg)); transition:transform .28s ease-out, border-color .25s, box-shadow .25s; will-change:transform;}
.shift, .panel, .verdict{position:relative; overflow:hidden;}
.kpi:after, .shift:after, .panel:after, .verdict:after, .scan:after{content:""; position:absolute; inset:0; pointer-events:none; border-radius:inherit; opacity:0; transition:opacity .3s;
  background:radial-gradient(260px circle at var(--mx,50%) var(--my,50%), rgba(53,224,255,.15), transparent 65%);}
@media (hover:hover){
  .kpi:hover:after, .shift:hover:after, .panel:hover:after, .verdict:hover:after, .scan:hover:after{opacity:1;}
  .kpi:hover{border-color:rgba(53,224,255,.45); box-shadow:0 18px 40px -22px rgba(53,224,255,.5);}
  .kpi.heat:hover{border-color:rgba(255,106,43,.5); box-shadow:0 18px 40px -22px rgba(255,106,43,.5);}
}

/* linha de varredura de baixa opacidade que cruza os indicadores de tempos em tempos */
.kpis{position:relative; overflow:clip; overflow-clip-margin:14px;}
.kpis:before{content:""; position:absolute; top:0; bottom:0; left:-20%; width:16%; pointer-events:none; z-index:2;
  background:linear-gradient(90deg, transparent, rgba(53,224,255,.07), rgba(242,246,250,.10), rgba(53,224,255,.07), transparent);
  animation:kscan 12s ease-in-out 5s infinite;}
@keyframes kscan{0%{left:-20%;}20%,100%{left:105%;}}

/* molduras das imagens: vidro fosco, borda com brilho e reflexo */
.scan{padding:6px; border:1px solid rgba(143,185,220,.30); border-radius:8px;
  background:linear-gradient(145deg, rgba(255,255,255,.08), rgba(255,255,255,.02));
  backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
  box-shadow:0 22px 50px -24px rgba(0,0,0,.9), 0 0 0 1px rgba(53,224,255,.07), 0 0 40px -14px rgba(53,224,255,.40);
  transition:box-shadow .3s, border-color .3s;}
.scan.bad{border-color:rgba(255,106,43,.45); box-shadow:0 22px 50px -24px rgba(0,0,0,.9), 0 0 0 1px rgba(255,106,43,.10), 0 0 40px -12px rgba(255,106,43,.45);}
.scan img{border-radius:4px;}
.scan:before{content:""; position:absolute; inset:0; z-index:1; pointer-events:none; border-radius:inherit;
  background:linear-gradient(118deg, rgba(255,255,255,.13) 0%, rgba(255,255,255,0) 30%, rgba(255,255,255,0) 72%, rgba(255,255,255,.05) 100%);}
.scan .c{width:14px; height:14px; top:auto; left:auto; right:auto; bottom:auto; z-index:2;}
.scan .tl{left:13px; top:13px;} .scan .tr{right:13px; top:13px;} .scan .bl{left:13px; bottom:13px;} .scan .br{right:13px; bottom:13px;}
.scan .laser{z-index:2;}

/* abas e ajustes de celular */
button[data-baseweb="tab"]{transition:color .2s;} button[data-baseweb="tab"]:hover{color:var(--weld);}
@media(max-width:700px){
  .block-container{padding-left:1rem; padding-right:1rem;}
  .bar{grid-template-columns:96px 1fr 46px; gap:8px; font-size:12.5px;}
  .kpi b{font-size:26px;} .kpi{padding:13px 14px 11px;}
  .brand .sub{font-size:14px;} .shift b{font-size:36px;}
  button[data-baseweb="tab"]{font-size:14px; padding:8px 10px;}
  .cm{font-size:11px;} .cm th{font-size:10.5px;}
  #sv-motion{top:8px; right:8px; font-size:11px; padding:4px 10px; opacity:.88;}
}
#sv-motion{position:fixed; top:12px; right:14px; z-index:2147483000; font:600 12.5px 'Saira',sans-serif; color:var(--cold); cursor:pointer;
  background:rgba(18,25,35,.72); border:1px solid var(--edge); border-radius:99px; padding:6px 13px; backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px);
  transition:color .2s, border-color .2s;}
#sv-motion:hover{color:var(--weld); border-color:var(--scan);}
/* modo reduzido: sem animações decorativas (o sistema pediu, ou a pessoa escolheu pelo botão) */
html.sv-low *{animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important;}
html.sv-low .kpi{transform:none !important;}
@media (prefers-reduced-motion: reduce){
  html:not(.sv-full) *{animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important;}
  html:not(.sv-full) .kpi{transform:none !important;}
}
</style>
"""

# Código que roda no documento pai (a página do Streamlit): fundo fluido e efeitos de mouse.
# Injetado uma única vez pelo iframe do topo; fica vivo mesmo se o iframe for recriado.
PARENT_JS = """
(function(){
if(window.__sv)return;window.__sv=1;
var d=document,root=d.documentElement;
var fine=matchMedia('(hover:hover) and (pointer:fine)').matches;
var sysReduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
var saved=null;try{saved=localStorage.getItem('sv-motion')}catch(e){}
var full=saved?saved==='full':!sysReduce;
var cv=d.createElement('canvas');cv.id='sv-bg';cv.setAttribute('aria-hidden','true');
cv.style.cssText='position:fixed;left:0;top:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
d.body.insertBefore(cv,d.body.firstChild);
var ctx=cv.getContext('2d'),W=0,H=0,S=.5,mx=.72,my=.3,tx=.72,ty=.3,T=0,pull=0;
function rs(){W=Math.ceil(innerWidth*S);H=Math.ceil(innerHeight*S);cv.width=W;cv.height=H;draw()}
function glow(x,y,r,c,a){var g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,'rgba('+c+','+a+')');g.addColorStop(1,'rgba('+c+',0)');ctx.fillStyle=g;ctx.fillRect(x-r,y-r,r*2,r*2)}
function draw(){
  var t=T;
  mx+=(tx-mx)*.04;my+=(ty-my)*.04;pull+=((full&&fine?1:0)-pull)*.05;
  ctx.globalCompositeOperation='source-over';ctx.fillStyle='#0A0D12';ctx.fillRect(0,0,W,H);
  ctx.globalCompositeOperation='lighter';
  glow(W*(.78+.06*Math.sin(t*.00011)),H*(.04+.05*Math.cos(t*.00009)),W*.55,'53,224,255',.13);
  glow(W*(.05+.05*Math.cos(t*.00008)),H*(.92+.04*Math.sin(t*.0001)),W*.5,'255,106,43',.10);
  if(pull>.01)glow(W*mx,H*my,W*.26,'143,163,184',.045*pull);
  var N=26,i,x,u,y,dx,dy,g,k,base,hot;
  for(i=0;i<N;i++){
    k=i/(N-1);base=H*(.06+.92*k);hot=(i%9===4);
    ctx.beginPath();
    for(x=0;x<=W+10;x+=10){
      u=x/W;
      y=base+Math.sin(u*5+t*.00022+i*.35)*H*.035+Math.sin(u*11-t*.00031+i*.8)*H*.012;
      dx=(u-mx)*W;dy=y-my*H;
      g=Math.exp(-(dx*dx+dy*dy)/(2*W*.11*W*.11));
      y-=dy*.22*g*pull;
      if(x===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
    }
    ctx.strokeStyle=hot?'rgba(255,106,43,.10)':'rgba(143,185,220,'+(.05+.05*Math.sin(i*1.3+t*.0003)).toFixed(3)+')';
    ctx.lineWidth=1;ctx.stroke();
  }
}
var raf=0,last=0;
function loop(now){raf=requestAnimationFrame(loop);var dt=now-last;if(dt<33)return;last=now;T+=Math.min(dt,100)*(full?1:.22);draw()}
function start(){if(!raf&&!d.hidden){last=performance.now();raf=requestAnimationFrame(loop)}}
function stop(){cancelAnimationFrame(raf);raf=0}
d.addEventListener('visibilitychange',function(){if(d.hidden)stop();else start()});
T=4000;rs();addEventListener('resize',rs);start();
/* botão de movimento */
var btn=d.createElement('button');btn.id='sv-motion';btn.type='button';
function label(){btn.textContent=full?'Movimento: completo':'Movimento: reduzido';btn.setAttribute('aria-pressed',full?'true':'false');btn.title=full?'Clique para reduzir os efeitos de movimento':'Clique para ligar todos os efeitos de movimento'}
function mode(){root.classList.toggle('sv-full',full);root.classList.toggle('sv-low',!full);label()}
btn.addEventListener('click',function(){full=!full;try{localStorage.setItem('sv-motion',full?'full':'low')}catch(e){}mode()});
d.body.appendChild(btn);mode();
window.__svFull=function(){return full};
/* mouse: brilho e inclinação dos cartões (só mouse, só no modo completo) */
if(fine){
  addEventListener('pointermove',function(e){tx=e.clientX/innerWidth;ty=e.clientY/innerHeight},{passive:true});
  var SEL='.kpi,.shift,.panel,.verdict,.scan',cur=null,pend=null,tick=false;
  var reset=function(el){if(el){el.style.removeProperty('--rx');el.style.removeProperty('--ry')}};
  var apply=function(){
    tick=false;var e=pend;if(!e)return;
    var el=(e.target&&e.target.closest)?e.target.closest(SEL):null;
    if(el!==cur){reset(cur);cur=el}
    if(el){
      var r=el.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
      el.style.setProperty('--mx',x+'px');el.style.setProperty('--my',y+'px');
      if(full&&el.classList.contains('kpi')){
        el.style.setProperty('--rx',(((y/r.height)-.5)*-7).toFixed(2)+'deg');
        el.style.setProperty('--ry',(((x/r.width)-.5)*9).toFixed(2)+'deg');
      }else reset(el);
    }
  };
  addEventListener('pointermove',function(e){pend=e;if(!tick){tick=true;requestAnimationFrame(apply)}},{passive:true});
  root.addEventListener('mouseleave',function(){reset(cur);cur=null});
}
setTimeout(function(){root.classList.add('sv-booted')},3200);
})();
"""

HERO_INJECT = "try{var PJS=" + json.dumps(PARENT_JS) + ";var P=window.parent;if(!P.__sv){var sc=P.document.createElement('script');sc.textContent=PJS;P.document.head.appendChild(sc)}}catch(e){}"

HERO = """
<link href="https://fonts.googleapis.com/css2?family=Saira:wght@500;700&display=swap" rel="stylesheet">
<style>html,body{margin:0;background:transparent}#w{border:1px solid #2A3646;border-radius:6px;overflow:hidden;background:#0A0D12}canvas{display:block}</style>
<div id="w"><canvas id="c" aria-label="Animação: tira de aço passando sob um laser que detecta defeitos" role="img"></canvas></div>
<script>
/*INJECT*/
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches,FINE=matchMedia('(hover:hover) and (pointer:fine)').matches;
let FE=null;try{FE=window.frameElement}catch(e){}
let mouseX=null,sheen=-300,sp=[],tOut=0;
function full(){try{return window.parent.__svFull?window.parent.__svFull():!RM}catch(e){return !RM}}
if(FE&&FINE){FE.style.transition='transform .3s ease-out';FE.style.willChange='transform';
 addEventListener('pointermove',e=>{if(!full()){FE.style.transform='';mouseX=null;return}clearTimeout(tOut);const nx=e.clientX/innerWidth-.5,ny=e.clientY/innerHeight-.5;
  FE.style.transform='perspective(1200px) rotateX('+(-ny*2.4).toFixed(2)+'deg) rotateY('+(nx*3.2).toFixed(2)+'deg)';mouseX=e.clientX});
 document.addEventListener('mouseout',e=>{if(!e.relatedTarget){tOut=setTimeout(()=>{FE.style.transform='';mouseX=null},140)}})}
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
const H=300,dpr=Math.min(window.devicePixelRatio||1,2);let W=1000;
function size(){W=document.getElementById('w').clientWidth||1000;cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+'px';cv.style.height=H+'px';ctx.setTransform(dpr,0,0,dpr,0,0)}
size();addEventListener('resize',size);
let seed=11;function r(){seed=(seed*16807)%2147483647;return seed/2147483647}
const TW=2800,SH=170;
const tex=document.createElement('canvas');tex.width=TW;tex.height=SH;const t=tex.getContext('2d');
let g=t.createLinearGradient(0,0,0,SH);g.addColorStop(0,'#566370');g.addColorStop(.5,'#7c8997');g.addColorStop(1,'#515d69');
t.fillStyle=g;t.fillRect(0,0,TW,SH);
for(let i=0;i<1100;i++){t.fillStyle='rgba('+(r()<.5?'255,255,255':'0,0,0')+','+(r()*.08)+')';t.fillRect(r()*TW,r()*SH,20+r()*200,1)}
for(let i=0;i<14000;i++){t.fillStyle='rgba(0,0,0,'+r()*.09+')';t.fillRect(r()*TW,r()*SH,1,1)}
const defs=[];
function crack(x,y){let px=x,py=y,a=r()*1.2-.6,minx=x,maxx=x,miny=y,maxy=y;t.strokeStyle='rgba(10,13,18,.92)';t.lineWidth=1.6;t.beginPath();t.moveTo(px,py);
 for(let i=0;i<16;i++){a+=r()*.9-.45;px+=7*Math.cos(a)+3;py+=7*Math.sin(a);t.lineTo(px,py);minx=Math.min(minx,px);maxx=Math.max(maxx,px);miny=Math.min(miny,py);maxy=Math.max(maxy,py)}t.stroke();
 defs.push({n:'Trinca',x:minx,y:miny,w:maxx-minx,h:maxy-miny+4})}
function incl(x,y){for(let i=0;i<6;i++){t.fillStyle='rgba(12,15,20,'+(.6+r()*.3)+')';t.beginPath();t.ellipse(x+r()*46,y+r()*30,2+r()*4,2+r()*3,r()*3,0,6.3);t.fill()}
 defs.push({n:'Inclusão',x:x-6,y:y-6,w:62,h:44})}
function scratch(x,y){t.strokeStyle='rgba(235,242,250,.7)';t.lineWidth=1.1;t.beginPath();t.moveTo(x,y);t.lineTo(x+150,y+r()*10-5);t.stroke();
 defs.push({n:'Arranhão',x:x-4,y:y-10,w:158,h:24})}
function scale(x,y){for(let i=0;i<500;i++){t.fillStyle='rgba('+(r()<.55?'20,22,26':'200,205,212')+','+(.15+r()*.4)+')';t.fillRect(x+r()*84,y+r()*56,1+r()*2,1+r()*2)}
 defs.push({n:'Carepa',x:x-4,y:y-4,w:92,h:64})}
function stain(x,y){const gg=t.createRadialGradient(x+36,y+24,2,x+36,y+24,44);gg.addColorStop(0,'rgba(20,16,12,.65)');gg.addColorStop(1,'rgba(20,16,12,0)');t.fillStyle=gg;t.fillRect(x-10,y-20,92,88);
 defs.push({n:'Mancha de oxidação',x:x-6,y:y-12,w:84,h:64})}
const fns=[[crack,300],[incl,780],[scratch,1180],[scale,1640],[stain,2060],[crack,2480]];
fns.forEach(([f,x],i)=>f(x,24+r()*(SH-100)));
defs.forEach(d=>{d.conf=93+r()*6.5;d.hit=0;d.prev=1e9});
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
let off=0,last=performance.now(),flagged=0,meters=0;
const LX=()=>W*.58,Y0=(H-SH)/2+24;
function burst(x,y){if(!full())return;for(let i=0;i<14&&sp.length<70;i++)sp.push({x:x,y:y,vx:-(40+Math.random()*170),vy:-(20+Math.random()*150),l:.5+Math.random()*.5})}
function bracket(x,y,w,h,col,a){ctx.strokeStyle=col;ctx.globalAlpha=a;ctx.lineWidth=2;const s=9;
 [[x,y,1,1],[x+w,y,-1,1],[x,y+h,1,-1],[x+w,y+h,-1,-1]].forEach(([cx,cy,dx,dy])=>{ctx.beginPath();ctx.moveTo(cx,cy+dy*s);ctx.lineTo(cx,cy);ctx.lineTo(cx+dx*s,cy);ctx.stroke()});ctx.globalAlpha=1}
function frame(now){
 const dt=Math.min(.05,(now-last)/1000);last=now;off+=(full()?96:24)*dt;meters=off/60;
 ctx.fillStyle='#0A0D12';ctx.fillRect(0,0,W,H);
 const o=off%TW;ctx.drawImage(tex,-o,Y0);ctx.drawImage(tex,TW-o,Y0);if(TW-o<W)ctx.drawImage(tex,2*TW-o,Y0);
 // bordas da tira
 let gg=ctx.createLinearGradient(0,Y0,0,Y0+SH);gg.addColorStop(0,'rgba(0,0,0,.45)');gg.addColorStop(.12,'rgba(0,0,0,0)');gg.addColorStop(.88,'rgba(0,0,0,0)');gg.addColorStop(1,'rgba(0,0,0,.5)');
 ctx.fillStyle=gg;ctx.fillRect(0,Y0,W,SH);
 // bisel, sombra sob a chapa e reflexo de luz que corre (segue o mouse, ou vai sozinho)
 ctx.fillStyle='rgba(255,255,255,.22)';ctx.fillRect(0,Y0,W,1);
 let sh=ctx.createLinearGradient(0,Y0+SH,0,Y0+SH+26);sh.addColorStop(0,'rgba(0,0,0,.55)');sh.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=sh;ctx.fillRect(0,Y0+SH,W,26);
 const sT=((now*.12)%(W+500))-250;sheen=(mouseX!==null&&full())?sheen+(mouseX-sheen)*.08:sT;
 let gx=ctx.createLinearGradient(sheen-110,0,sheen+110,0);gx.addColorStop(0,'rgba(255,255,255,0)');gx.addColorStop(.5,'rgba(255,255,255,.11)');gx.addColorStop(1,'rgba(255,255,255,0)');ctx.fillStyle=gx;ctx.fillRect(sheen-110,Y0,220,SH);
 // zona analisada
 const lx=LX();ctx.fillStyle='rgba(53,224,255,.07)';ctx.fillRect(0,Y0,lx,SH);
 // régua
 ctx.fillStyle='#8FA3B8';ctx.font='500 10px Saira, sans-serif';ctx.strokeStyle='rgba(143,163,184,.55)';ctx.lineWidth=1;
 for(let k=Math.floor(off/15);k*15-off<W+15;k++){const x=k*15-off,big=k%4===0;ctx.beginPath();ctx.moveTo(x,Y0-6);ctx.lineTo(x,Y0-(big?16:10));ctx.stroke();
  if(big)ctx.fillText((k/4)+' m',x+3,Y0-20)}
 // defeitos
 defs.forEach(d=>{let sx=(((d.x-off)%TW)+TW)%TW;if(sx>TW-260)sx-=TW;
  if(d.prev>lx&&sx<=lx&&sx>lx-30){d.hit=now;flagged++;burst(lx,Y0+d.y+d.h/2)}d.prev=sx;
  if(d.hit){const age=(now-d.hit)/1000,al=Math.max(0,Math.min(1,(5-age)/1.2)),bx=sx-3,by=Y0+d.y-3,bw=d.w+6,bh=d.h+6;
   if(al>0&&bx+bw>0&&bx<W){ctx.fillStyle='rgba(255,106,43,'+.1*al+')';ctx.fillRect(bx,by,bw,bh);bracket(bx,by,bw,bh,'#FF6A2B',al);
    const lab=d.n+'  '+d.conf.toFixed(1)+'%';ctx.font='700 12px Saira, sans-serif';const tw=ctx.measureText(lab).width+14;
    ctx.globalAlpha=al;ctx.fillStyle='#FF6A2B';ctx.fillRect(bx,by-20,tw,19);ctx.fillStyle='#14080a';ctx.fillText(lab,bx+7,by-6);ctx.globalAlpha=1}}});
 // laser
 let bg=ctx.createLinearGradient(lx-90,0,lx,0);bg.addColorStop(0,'rgba(53,224,255,0)');bg.addColorStop(1,'rgba(53,224,255,.22)');ctx.fillStyle=bg;ctx.fillRect(lx-90,Y0-10,90,SH+20);
 ctx.shadowColor='#35E0FF';ctx.shadowBlur=18;ctx.fillStyle='#35E0FF';ctx.fillRect(lx-1,Y0-26,2,SH+42);ctx.shadowBlur=0;
 ctx.fillStyle='#35E0FF';ctx.beginPath();ctx.moveTo(lx-6,Y0-30);ctx.lineTo(lx+6,Y0-30);ctx.lineTo(lx,Y0-22);ctx.fill();
 // faíscas discretas na detecção
 if(sp.length){ctx.globalCompositeOperation='lighter';for(const p of sp){p.x+=p.vx*dt;p.y+=p.vy*dt;p.vy+=380*dt;p.l-=dt;
  ctx.fillStyle='rgba(255,'+(150+Math.random()*80|0)+',70,'+Math.max(0,p.l).toFixed(2)+')';ctx.fillRect(p.x,p.y,2,2)}
  sp=sp.filter(p=>p.l>0);ctx.globalCompositeOperation='source-over'}
 // vinheta
 let v=ctx.createLinearGradient(0,0,W,0);v.addColorStop(0,'rgba(10,13,18,.85)');v.addColorStop(.1,'rgba(10,13,18,0)');v.addColorStop(.9,'rgba(10,13,18,0)');v.addColorStop(1,'rgba(10,13,18,.85)');ctx.fillStyle=v;ctx.fillRect(0,0,W,H);
 // HUD
 ctx.font='700 13px Saira, sans-serif';ctx.fillStyle='#F2F6FA';ctx.fillText('Linha de inspeção · câmera 1',18,24);
 ctx.font='500 12px Saira, sans-serif';ctx.fillStyle='#8FA3B8';ctx.fillText('Demonstração animada, imagens ilustrativas',18,42);
 ctx.textAlign='right';ctx.fillStyle='#8FA3B8';ctx.fillText('metros varridos',W-18,H-38);ctx.fillText('defeitos sinalizados',W-18,H-14);
 ctx.font='700 20px Saira, sans-serif';ctx.fillStyle='#35E0FF';ctx.fillText(meters.toFixed(1).replace('.',','),W-150,H-34);ctx.fillStyle='#FF6A2B';ctx.fillText(String(flagged),W-150,H-10);ctx.textAlign='left';
 // estado
 ctx.font='700 12px Saira, sans-serif';ctx.fillStyle='#35E0FF';ctx.fillText('● analisando',18,H-14);
 requestAnimationFrame(frame)}
requestAnimationFrame(frame);
</script>
"""


@st.cache_resource
def carregar():
    net = DefectNet()
    net.load_state_dict(torch.load(os.path.join(AQUI, "artifacts", "model.pt"), map_location="cpu"))
    net.eval()
    metrics = json.load(open(os.path.join(AQUI, "artifacts", "metrics.json")))
    x = torch.tensor(gerar("trinca", np.random.default_rng(0)))[None, None]
    with torch.no_grad():
        net(x)
        t0 = time.perf_counter()
        for _ in range(20):
            net(x)
    ms = (time.perf_counter() - t0) / 20 * 1000
    params = sum(p.numel() for p in net.parameters())
    return net, metrics, ms, params


net, metrics, LAT_MS, PARAMS = carregar()


def prever(img):
    x = torch.tensor(img)[None, None]
    with torch.no_grad():
        p = torch.softmax(net(x), 1)[0].numpy()
    k = int(p.argmax())
    return k, p, net.cam(x, k)


def heat(img, cam):
    g = (img * 255).astype(np.uint8)
    h = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    base = np.stack([g] * 3, -1)
    return cv2.addWeighted(base, 0.5, h, 0.5, 0)


def b64(arr, scale=1):
    a = arr if arr.dtype == np.uint8 else (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    if scale != 1:
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if a.ndim == 3:
        a = a[..., ::-1]
    ok, buf = cv2.imencode(".png", a)
    return base64.b64encode(buf.tobytes()).decode()


def H(s):
    return "\n".join(l.strip() for l in s.splitlines() if l.strip())


def moldura(img, ruim, legenda, laser=True):
    return H(f"""<div class="scan {'bad' if ruim else ''}"><img alt="{legenda}" src="data:image/png;base64,{b64(img, 4)}"/>
    {'<div class="laser"></div>' if laser else ''}<i class="c tl"></i><i class="c tr"></i><i class="c bl"></i><i class="c br"></i></div>
    <p class="cap">{legenda}</p>""")


def anel(p, cor):
    off = 276.5 * (1 - p)
    return H(f"""<div class="ringwrap"><svg class="ring" viewBox="0 0 100 100" style="--off:{off:.1f}">
    <circle class="bg" cx="50" cy="50" r="44"/><circle class="fg" cx="50" cy="50" r="44" style="stroke:{cor}"/></svg>
    <span>{p*100:.1f}%</span></div>""")


def barras(p, k):
    ordem = np.argsort(-p)
    linhas = ""
    for i, j in enumerate(ordem):
        linhas += (f'<div class="bar {"top" if j == k else ""}"><span>{NOMES[CLASSES[j]]}</span>'
                   f'<div class="t"><i style="--w:{max(p[j]*100, .6):.1f}%;animation-delay:{i*70}ms"></i></div>'
                   f'<em>{p[j]*100:.1f}%</em></div>')
    return f'<div class="bars">{linhas}</div>'


# ------------------------------------------------------------------ cabeçalho
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(H("""<div class="brand"><div><span class="live"><i></i>Inspeção superficial por visão computacional</span>
<h1>SteelVision</h1></div>
<p class="sub">Uma câmera, uma rede neural e uma decisão em milissegundos: aprovar a chapa ou mandar para revisão,
mostrando onde está o defeito.</p></div>"""), unsafe_allow_html=True)
HERO_HTML = HERO.replace("/*INJECT*/", HERO_INJECT)
if hasattr(st, "iframe"):
    st.iframe(HERO_HTML, height=304)  # conteúdo fixo escrito neste arquivo, não vem do usuário
else:
    components.html(HERO_HTML, height=304)
st.markdown(H(f"""<div class="kpis">
<div class="kpi"><b>{metrics['acc_teste']*100:.1f}%</b><small>acurácia no teste (dados sintéticos)</small></div>
<div class="kpi"><b>{len(CLASSES)}</b><small>classes: 5 defeitos + sem defeito</small></div>
<div class="kpi heat"><b>{LAT_MS:.1f} ms</b><small>por imagem, medido em CPU agora</small></div>
<div class="kpi"><b>{PARAMS/1000:.0f} mil</b><small>parâmetros, roda sem GPU</small></div></div>"""),
            unsafe_allow_html=True)

t1, t2, t3 = st.tabs(["Inspeção", "Linha de produção", "Desempenho do modelo"])

# ------------------------------------------------------------------ inspeção
with t1:
    c0, c1 = st.columns([1, 3])
    with c0:
        modo = st.radio("Origem da imagem", ["Gerar amostra", "Enviar imagem"])
        img = None
        if modo == "Gerar amostra":
            cls = st.selectbox("Defeito a simular", CLASSES, index=1, format_func=NOMES.get)
            seed = st.number_input("Semente (muda a amostra)", 0, 9999, 7)
            img = gerar(cls, np.random.default_rng(int(seed)))
        else:
            f = st.file_uploader("Foto da superfície", type=["png", "jpg", "jpeg", "bmp"])
            if f:
                img = np.array(Image.open(f).convert("L").resize((SIZE, SIZE)), np.float32) / 255
            else:
                st.info("Envie uma foto em escala de cinza ou colorida. Ela é reduzida para 96×96 px.")
    if img is not None:
        k, p, cam = prever(img)
        ok = CLASSES[k] == "sem_defeito"
        with c1:
            a, b = st.columns(2)
            a.markdown(moldura(img, not ok, "Superfície inspecionada"), unsafe_allow_html=True)
            b.markdown(moldura(heat(img, cam), not ok, "Mapa de atenção: onde o modelo viu o defeito"), unsafe_allow_html=True)
            cor = "#3DDC97" if ok else "#FF6A2B"
            texto = ("Nenhum defeito encontrado. A chapa segue para a próxima etapa." if ok else
                     "Defeito encontrado. Separe a chapa e envie para revisão do inspetor.")
            if p[k] < 0.8:
                texto += " Confiança baixa: peça uma segunda análise humana."
            st.markdown(H(f"""<div class="verdict {'ok' if ok else 'bad'}">{anel(float(p[k]), cor)}
            <div><h3>{'Chapa aprovada' if ok else 'Chapa reprovada: ' + NOMES[CLASSES[k]]}</h3><p>{texto}</p></div></div>"""),
                        unsafe_allow_html=True)
            st.markdown(barras(p, k), unsafe_allow_html=True)

# ------------------------------------------------------------------ linha
with t2:
    st.markdown('<p class="sec">Simulação de três turnos</p>', unsafe_allow_html=True)
    st.caption("O modelo classifica cada chapa do lote. O turno da noite recebe mais defeitos de propósito, para mostrar o alerta.")
    a, b, c = st.columns(3)
    n = a.slider("Chapas por turno", 50, 400, 150)
    taxa = b.slider("Taxa média de defeitos (%)", 1, 30, 10) / 100
    lim = c.slider("Alertar acima de (%)", 1, 30, 12) / 100
    if st.button("Rodar simulação", type="primary"):
        rng = np.random.default_rng(42)
        linhas, thumbs = [], []
        barra = st.progress(0.0, text="Inspecionando chapas…")
        for ti, turno in enumerate(["Manhã", "Tarde", "Noite"]):
            tx = taxa * [0.8, 1.0, 1.6][ti]
            w = np.array([1 - tx] + [tx / 5] * 5)
            for i in range(n):
                real = int(rng.choice(6, p=w))
                im = gerar(CLASSES[real], rng)
                k, p, _ = prever(im)
                linhas.append({"turno": turno, "real": CLASSES[real], "previsto": CLASSES[k]})
                if len(thumbs) < 60 and i % max(1, n // 20) == 0:
                    thumbs.append((b64(im, 1), CLASSES[k] != "sem_defeito", CLASSES[k] != CLASSES[real]))
            barra.progress((ti + 1) / 3, text=f"Turno {turno} concluído")
        barra.empty()
        df = pd.DataFrame(linhas)
        df["defeito"] = df.previsto != "sem_defeito"
        resumo = df.groupby("turno", sort=False).defeito.agg(["mean", "sum", "size"])
        cards = ""
        for t, r in resumo.iterrows():
            al = r["mean"] > lim
            cards += (f'<div class="shift {"alert" if al else ""}"><h4>Turno da {t.lower()}</h4>'
                      f'<b>{r["mean"]*100:.1f}%</b><span class="tag">{"Alerta" if al else "Normal"}</span>'
                      f'<small>{int(r["sum"])} de {int(r["size"])} chapas sinalizadas</small></div>')
        st.markdown(f'<div class="shifts">{cards}</div>', unsafe_allow_html=True)

        st.markdown('<p class="sec">Defeitos por tipo</p>', unsafe_allow_html=True)
        cont = df[df.defeito].previsto.value_counts()
        mx = max(cont.max(), 1) if len(cont) else 1
        html = '<div class="bars panel">'
        for i, (cl, v) in enumerate(cont.items()):
            html += (f'<div class="bar {"top" if i == 0 else ""}"><span>{NOMES[cl]}</span><div class="t">'
                     f'<i style="--w:{v/mx*100:.0f}%;animation-delay:{i*80}ms"></i></div><em>{v}</em></div>')
        st.markdown(html + "</div>", unsafe_allow_html=True)

        st.markdown('<p class="sec">Amostra da esteira</p>', unsafe_allow_html=True)
        st.caption("Laranja: sinalizada como defeito. Azul: o modelo errou o tipo (ou deixou passar). Sem borda destacada: aprovada.")
        st.markdown('<div class="feed">' + "".join(
            f'<img class="{"f" if f else ("d" if d else "")}" src="data:image/png;base64,{s}" alt="chapa"/>'
            for s, d, f in thumbs) + "</div>", unsafe_allow_html=True)
        erros = int((df.real != df.previsto).sum())
        st.markdown(f'<div class="note"><b>{int(df.defeito.sum())} de {len(df)} chapas sinalizadas.</b> '
                    f'Cada defeito pego aqui evita que a peça avance para etapas de maior custo. '
                    f'Erros de classificação no lote: {erros}.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="note">Ajuste os controles e clique em <b>Rodar simulação</b> para ver os turnos.</div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ modelo
with t3:
    cm = np.array(metrics["matriz_confusao"])
    cab = "".join(f"<th>{NOMES[c]}</th>" for c in CLASSES)
    corpo = ""
    for i, c in enumerate(CLASSES):
        tot = max(cm[i].sum(), 1)
        cel = ""
        for j in range(len(CLASSES)):
            v = cm[i, j]
            if i == j:
                bgc = f"rgba(53,224,255,{.12 + .6 * v / tot:.2f})"
            else:
                bgc = f"rgba(255,106,43,{min(.9, .25 + v / tot * 6):.2f})" if v else "rgba(42,54,70,.35)"
            cel += f'<td style="background:{bgc}">{v}</td>'
        corpo += f'<tr><th class="r">{NOMES[c]}</th>{cel}</tr>'
    st.markdown('<p class="sec">Onde o modelo acerta e erra</p>', unsafe_allow_html=True)
    st.caption("Cada linha é a classe real; cada coluna, o que o modelo respondeu. A diagonal é acerto; células laranja são confusões.")
    st.markdown(f'<div class="panel"><table class="cm"><tr><th></th>{cab}</tr>{corpo}</table></div>', unsafe_allow_html=True)

    st.markdown('<p class="sec">Precisão e recall por classe</p>', unsafe_allow_html=True)
    cols = st.columns(2)
    for col, (nome, key) in zip(cols, [("Recall (defeitos encontrados)", "recall"), ("Precisão (alarmes corretos)", "precisao")]):
        h = f'<div class="panel"><div style="color:var(--cold);margin-bottom:10px">{nome}</div><div class="bars">'
        for i, cl in enumerate(CLASSES):
            v = metrics[key][i]
            h += (f'<div class="bar top"><span>{NOMES[cl]}</span><div class="t"><i style="--w:{v*100:.1f}%;animation-delay:{i*70}ms"></i></div>'
                  f'<em>{v*100:.1f}%</em></div>')
        col.markdown(h + "</div></div>", unsafe_allow_html=True)
    st.markdown(H("""<div class="note"><b>Transparência:</b> os dados deste painel são sintéticos, então a acurácia é um teto
    otimista. Com imagens reais de linha (iluminação, ruído, variação de material) é preciso retreinar e validar. O README
    mostra como usar o dataset público NEU.</div>"""), unsafe_allow_html=True)
