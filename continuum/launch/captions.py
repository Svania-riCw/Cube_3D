"""Cue points measured against the English master. Keep the end credits clear."""
import os
from pathlib import Path
cues=[
(.68,3.60,"A camera can see three sides of a cube at once."),
(3.96,5.69,"How do we find the other three?"),
(6.21,8.29,"One way is to take six photos."),
(8.37,10.02,"YOLO finds the corners,"),
(10.02,12.74,"so we can straighten each face and read its colors."),
(13.20,15.26,"Or just turn the cube."),
(15.35,17.94,"A vision language model remembers each face"),
(17.94,19.71,"as it slips out of view."),
(20.28,22.05,"In these ten examples,"),
(22.05,24.87,"the cube's rules helped correct three readings."),
(25.28,26.94,"Here's the third recording."),
(26.94,28.36,"From the colors we saw,"),
(28.36,31.16,"the solver found a way back in twenty moves."),
(32.22,35.39,"Now, replace the colors with photographs."),
(35.54,37.89,"Every tile has a right way up."),
(38.18,41.28,"When the light changes, matching colors can fail."),
(41.52,43.87,"Look at the patterns along the edges."),
(44.21,46.94,"One photograph gives us a sense of depth."),
(48.91,51.15,"But what lies behind the dome?"),
(52.14,54.03,"We can find the same details"),
(54.03,56.87,"in photos taken from different angles."),
(57.19,59.11,"Two hundred and twenty-eight aerial views"),
(59.11,62.47,"give us a cloud of points in three dimensions."),
(62.53,64.62,"We connect them into a surface,"),
(64.64,67.89,"then bring back the colors from the photographs."),
(71.43,75.22,"What happens if we take all that color away?"),
(75.76,78.17,"We scramble fifty-four pieces of architecture"),
(78.17,80.21,"across the cube."),
(80.74,82.57,"Where two pieces meet,"),
(82.57,85.79,"their heights and slopes should line up."),
(86.26,89.95,"Here, shape alone puts every piece in its place."),
(90.45,94.84,"Eight turns bring the six buildings back together."),
(96.51,100.77,"A world you can hold in your hand.")]
ass="""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Film,Liberation Sans,51,&H00FFFFFF,&H00FFFFFF,&H270E0D0D,&H00000000,-1,0,0,0,100,100,0,0,3,6,0,2,16,16,15,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
def stamp(t,cc):
    m,s=divmod(round(t*100),6000)
    return f'0:{m:02d}:{s//100:02d}.{s%100:02d}' if cc else f'00:{m:02d}:{s//100:02d},{s%100:02d}0'
srt=''
for n,(a,b,line) in enumerate(cues,1):
    assert a<b and (n==1 or a>=cues[n-2][1])
    ass+=f'Dialogue: 0,{stamp(a,True)},{stamp(b,True)},Film,,0,0,{135 if a>95 else 15},,{line}\n'
    srt+=f'{n}\n{stamp(a,False)} --> {stamp(b,False)}\n{line}\n\n'
d=Path(os.environ['MIRROR_WORK'])
(d/'captions.ass').write_text(ass)
(d/'CUBE.en.srt').write_text(srt)
