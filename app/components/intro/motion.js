const root = document.getElementById('root');
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
let stage = null, sent = false, timer;
function send(type, data={}) { window.parent.postMessage({isStreamlitMessage:true,type,...data}, '*'); }
function resize(){send('streamlit:setFrameHeight',{height:Math.ceil(document.documentElement.scrollHeight)+2});}
function next(){if(sent)return;sent=true;clearTimeout(timer);send('streamlit:setComponentValue',{value:'continue',dataType:'json'});}
function render(s){if(stage===s)return;stage=s;sent=false;clearTimeout(timer);
root.className=window.gsap&&!reduced?'':'fallback';
root.innerHTML=s==='splash'?`<section class="splash"><div class="orbit" aria-hidden="true"></div><div><img class="logo reveal" src="logo.svg" alt="SpamSense shield"><div class="wordmark reveal">SpamSense.</div><p class="eyebrow reveal">Intelligent SMS detection</p><button class="reveal" id="next">Continue</button></div></section>`:`<div class="eyebrow reveal">SpamSense / SMS INTELLIGENCE</div><section class="hero"><div><h1 class="reveal">Read the signal.<br><span class="accent">Recognize suspicious messages.</span></h1><p class="reveal">Explore AI-powered SMS classification and understand the evidence behind each prediction.</p><button id="next" class="reveal">Open detector →</button></div><img class="reveal" src="hero.svg" alt="Illustration of a shield separating message signals"></section><section class="steps"><article class="step reveal"><span class="eyebrow">01 / Input</span><strong>Enter a message</strong><p>Use an example or enter an SMS without sensitive details.</p></article><article class="step reveal"><span class="eyebrow">02 / Analyze</span><strong>Identify the signal</strong><p>The trained classifier evaluates text features for spam or ham.</p></article><article class="step reveal"><span class="eyebrow">03 / Understand</span><strong>Explore the evidence</strong><p>Review the model score and influential words before making a decision.</p></article></section><p class="note">Educational AI demonstration. Predictions can be wrong; no messages are automatically blocked.</p>`;
document.getElementById('next').addEventListener('click',next);
if(window.gsap&&!reduced){const tl=gsap.timeline();tl.from(root.querySelectorAll('.reveal'),{opacity:0,y:22,duration:.65,stagger:.12,ease:'power3.out'});if(s==='splash')tl.from('.logo',{scale:.6,rotation:-12,duration:.65},0);}
if(s==='splash'&&!reduced)timer=setTimeout(next,1800);resize();}
window.addEventListener('message',e=>{if(e.source!==window.parent||e.data?.type!=='streamlit:render')return;render(e.data.args.stage);});
new ResizeObserver(resize).observe(root);send('streamlit:componentReady',{apiVersion:1});resize();
