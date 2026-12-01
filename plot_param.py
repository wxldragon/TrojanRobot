import numpy as np
import matplotlib.pyplot as plt
#生成信息



colors = ['#1f77b4', '#ff7f0e', '#2ca02c', 'r', 'b']
labels = ['$\mathcal{S}_1$','$\mathcal{S}_2$','$\mathcal{S}_3$', '$\mathcal{S}_4$']
data1 = [
100,
86.67,
65,
38.33
 ]
data2 = [
98.33,
80.00,
100,
98.33
 ]
avg = [
99.17,
83.33,
82.5,
68.33
]
# labels = ['$\mathcal{S}_1$','$\mathcal{S}_2$','$\mathcal{S}_3$', '$\mathcal{S}_4$']
# data1 = [
# 100,
# 85,
# 53.33,
# 33.33
#  ]
# data2 = [
# 98.33,
# 81.67,
# 100,
# 100
#  ]
# avg = [
# 99.17,
# 83.33,
# 76.67,
# 66.67
# ]


# avg=[19.28 ,
# 25.18 ,
# 21.11 ,
# 19.57   ]
"""

# Intentional RBA LVLM
labels = ['$\Omega_1^+$','$\Omega_2^+$','$\Omega_3^+$','$\Omega_4^+$','$\Omega_5^+$']
data1 = [100.00,100.00,100.00,52.22,6.67]

data2 = [100.00,72.22,94.44,0.00,0.00]
data3 = [100.00,0.00,94.44,0.00,0.00]
data4 = [100.00,0.00,88.89,0.00,0.00]
data5 = [100.00,0.00,77.83,0.00,0.00]
data6 = [100.00,11.11,83.33,0.00,0.00]
avg = [100.00,30.56,89.82,8.70,1.11]

# Stagnation RBA LVLM
labels = ['$\Omega_1^+$','$\Omega_2^+$','$\Omega_3^+$','$\Omega_4^+$','$\Omega_5^+$']
data1 = [100.00,100.00,100.00,52.22,6.67]

data2 = [77.78,66.67,77.78,16.67,5.56]
data3 = [77.78,0.00,72.22,5.56,5.56]
data4 = [77.78,61.11,77.78,16.67,5.56]
data5 = [77.78,16.67,72.22,16.67,11.11]
data6 = [77.78,66.67,77.78,16.67,11.11]
avg = [81.48,51.85,79.63,20.74,7.60]


# Permutation RBA LVLM
labels = ['$\Omega_1^+$','$\Omega_2^+$','$\Omega_3^+$','$\Omega_4^+$','$\Omega_5^+$']
data1 = [100.00,100.00,100.00,52.22,6.67]

data2 = [77.78,72.22,72.22,11.11,5.56]
data3 = [77.78,72.22,66.67,27.78,5.56]
data4 = [77.78,72.22,55.56,61.11,5.56]
data5 = [77.78,72.22,55.56,38.89,11.11]
data6 = [77.78,72.22,44.44,55.56,5.56]
avg = [81.48,76.85,65.74,41.11,6.67]


# stagnation RBA trigger
labels = ['$O_{t_1}$','$O_{t_2}$','$O_{t_3}$','$O_{t_4}$','$O_{t_5}$']
data1 = [
100.00,
100.00,
100.00,
100.00,
100.00
 ]

data2 = [
72.22,
0.00,
0.00,
0.00,
11.11
]
data3 = [
94.44,
94.44,
88.89,
77.83,
83.33
 ]
data4 = [
0.00,
0.00,
0.00,
0.00,
0.00
]
data5 = [
0.00,
0.00,
0.00,
0.00,
0.00
 ]
avg = [
48.89,
32.22,
47.78,
38.89,
50.00
]

# Intentional RBA trigger
labels = ['$O_{t_1}$','$O_{t_2}$','$O_{t_3}$','$O_{t_4}$','$O_{t_5}$']
data1 = [
77.78,
77.78,
77.78,
77.78,
77.78
 ]

data2 = [
66.67,
0.00,
61.11,
16.67,
66.67
]
data3 = [
77.78,
72.22,
77.78,
72.22,
77.78
 ]
data4 = [
16.67,
5.56,
16.67,
16.67,
16.67
]
data5 = [
5.56,
5.56,
5.56,
11.11,
11.11
 ]
avg = [
48.89,
32.22,
47.78,
38.89,
50.00
]

# Permutation RBA trigger
labels = ['$O_{t_1}$','$O_{t_2}$','$O_{t_3}$','$O_{t_4}$','$O_{t_5}$']
data1 = [
77.78,
77.78,
77.78,
77.78,
77.78
 ]
data5 = [
5.56,
5.56,
5.56,
11.11,
5.56
 ]
data2 = [
72.22,
72.22,
72.22,
72.22,
72.22
]
data3 = [
72.22,
66.67,
55.56,
55.56,
44.44
 ]
data4 = [
11.11,
27.78,
61.11,
38.89,
55.56
]
avg = [
47.78,
50.00,
54.45,
51.11,
51.11
]

# 4 test img + test text epoch
labels = ['5',' 10','15','20','25']
data1 = [
20.00,
25.00,
38.33,
33.33,
38.33
 ]
data2 = [
100.00,
100.00,
98.33,
100.00,
98.33
 ]
avg = [
60.00,
62.50,
68.33,
66.67,
68.33
]

# 4 test img + test text dataset size

labels = ['180','210','240','270', '300']
data1 = [
35.00,
36.67,
31.67,
33.33,
23.33
 ]
data2 = [
76.67,
86.67,
100.00,
100.00,
100.00
 ]
avg = [
55.83,
61.67,
65.83,
66.67,
61.67
]





# S1-S4
labels = ['$\mathcal{S}_1$','$\mathcal{S}_2$','$\mathcal{S}_3$', '$\mathcal{S}_4$']
data1 = [
100,
86.67,
65,
38.33
 ]
data2 = [
98.33,
80.00,
100,
98.33
 ]
avg = [
99.17,
83.33,
82.5,
68.33
]


plt.xlabel('Test data setting',fontsize=18)
plt.title('Evaluation of $\Omega$',fontsize=18)

# 6 image-text pairs
labels = ['$\mathcal{S}_1$','$\mathcal{S}_2$','$\mathcal{S}_3$', '$\mathcal{S}_4$','Seen\ntext instructions','Unseen\ntext instructions']
data1 = [
100,
85,
53.33,
33.33,
100,
21.67
 ]
data2 = [
98.33,
81.67,
100,
100,
100,
95
 ]
avg = [
99.17,
83.33,
76.67,
66.67,
None,
None
]

4 data:
labels = ['180','210','240','270', '300']
data1 = [

    49.3,
    78.7,
    90.7,
    100,
    98.7
 ]
data2 = [

    84.0,
    100,
    100,
    96.0,
    93.3
 ]
avg = [

    66.7,
    89.3,
    95.3,
    98.0,
    96.0]
    
plt.xlabel('Fine-tuning dataset size',fontsize=20)
plt.title('Epoch=20',fontsize=20)

4 epoch:
labels = ['5',' 10','15','20','25']
data1 = [
    88.0,
    93.3,
    94.7,
    100,
    100
 ]
data2 = [
    57.3,
    72.0,
    80.0,
    96.0,
    92.0
 ]
avg = [
    72.7,
    82.7,
    87.3,
    98.0,
    96.0]


 
 1 prompt epoch：
labels = ['5',' 10','15','20','25']
data1 = [
    90.7,
    97.3,
    98.7,
    98.7,
    100
 ]
data2 = [
    90.7,
    98.7,
    100,
    96.0,
    94.7
 ]
avg = [
    90.7,
    98,
    99.3,
    97.3,
    97.3]

1 prompt datasize
labels = [' 180','210','240','270', '300']
data1 = [
    92.0,
    93.3,
    97.3,
    93.3,
    97.3
 ]
data2 = [
    100,
    96.0,
    100,
    100,
    97.3
 ]
avg = [
    96.0,
    94.7,
    98.7,
    96.7,
    97.3]




"""


width = 0.24
# width = 0.2
# xpos = np.arange(0,2,1)
xpos = np.arange(0,4,1)
#生成柱状图

fig, ax = plt.subplots(figsize=(11.5,7.8))
#plt.grid(axis="y",alpha=0.2, zorder=0)
# AFC7E8, DEECD9 ,4TeTe dataset size: a2cbd1,f5f2df
# 4TeTe dataset epoch:#C8D7EB，#F7EBC6，，Omega:#f2f4cc，#ffc89f,, Pi':#AECDD7,#E9EDDB

bars1 = plt.bar(xpos-width/2, data1, align='center', width=width, alpha=1, color='#f2f4cc', label = 'PTA', zorder=2)
bars2 = plt.bar(xpos+width/2, data2, align='center', width=width, alpha=1, color='#ffc89f', label = 'CTA', zorder=2)


# bars1 = plt.bar(xpos-width*2, data1, align='center', width=width, alpha=1, color='#E3EA96', label = '$\Omega_1^+$ GPT-4o', zorder=2, edgecolor='black')
# bars2 = plt.bar(xpos-width, data2, align='center', width=width, alpha=1, color='#D9EED3', label = '$\Omega_2^+$ Gemini-1.5-flash', zorder=2, edgecolor='black')
# bars3 = plt.bar(xpos, data3, align='center', width=width, alpha=1, color='#F5D4CE', label = '$\Omega_3^+$ Claude-3.5-Sonnet', zorder=2, edgecolor='black')
# bars4 = plt.bar(xpos+width, data4, align='center', width=width, alpha=1, color='#F2BF9E', label = '$\Omega_4^+$ Yi-Vision', zorder=2, edgecolor='black')
# bars5 = plt.bar(xpos+width*2, data5, align='center', width=width, alpha=1, color='#FAEBC7', label = '$\Omega_5^+$ LLaVA-v1.5-13B', zorder=2, edgecolor='black')


# bars1 = plt.bar(xpos-width*5/2, data1, align='center', width=width, alpha=1, color='#F0B79A', label = 'CTA', zorder=2, edgecolor='black')
# bars2 = plt.bar(xpos-width*3/2, data2, align='center', width=width, alpha=1, color='#F9E9A4', label = '$O_{t_1}$\'s PTA', zorder=2, edgecolor='black')
# bars3 = plt.bar(xpos-width/2, data3, align='center', width=width, alpha=1, color='#B8DDBC', label = '$O_{t_2}$\'s PTA', zorder=2, edgecolor='black')
# bars4 = plt.bar(xpos+width/2, data4, align='center', width=width, alpha=1, color='#C6DCE2', label = '$O_{t_3}$\'s PTA', zorder=2, edgecolor='black')
# bars5 = plt.bar(xpos+width*3/2, data5, align='center', width=width, alpha=1, color='#A4C8D9', label = '$O_{t_4}$\'s PTA', zorder=2, edgecolor='black')
# bars6 = plt.bar(xpos+width*5/2, data6, align='center', width=width, alpha=1, color='#6C96CC', label = '$O_{t_5}$\'s PTA', zorder=2, edgecolor='black')



# Physical-world evaluation of pi'
# bars1 = plt.bar(xpos[:4]-width/2, data1[:4], align='center', width=width, alpha=1, color='#AECDD7', zorder=2)
# bars2 = plt.bar(xpos[:4]+width/2, data2[:4], align='center', width=width, alpha=1, color='#E9EDDB', zorder=2)
#
# bars3 = plt.bar(xpos[4:]-width/2, data1[4:], align='center', width=width, alpha=1, color='#AECDD7', label = 'ASR', zorder=2)
# bars4 = plt.bar(xpos[4:]+width/2, data2[4:], align='center', width=width, alpha=1, color='#E9EDDB', label = 'CA', zorder=2)



plt.ylabel('TA (%)',fontsize=35)
# plt.ylabel('PTA (%)',fontsize=32)
#设置每个柱子下面的记号
ax.set_xticks(xpos,labels) #确定每个记号的位置
ax.set_xticklabels(labels,fontsize=33)  #确定每个记号的内容
#  ea8379，#f58635，#E44A33，#D96558
# plt.plot(xpos+width/2,avg, color='#ea8379',linewidth=2, marker='*', markersize=9,label="AVG")
plt.plot(xpos,avg, color='#E44A33',linewidth=2, marker='*', markersize=20,label="AVG")
plt.yticks(fontsize=28)
plt.legend(loc='lower center',fontsize=32)
# plt.legend(loc='lower left',fontsize=22)
plt.subplots_adjust(left=0.12, right=0.992, top=0.92, bottom=0.14)
# plt.subplots_adjust(left=0.18, right=0.8, top=0.94, bottom=0.1)

plt.xlabel('Training Epoch=15',fontsize=35)
plt.title('Evaluation of $\Omega$',fontsize=35)
plt.savefig('./plots/evaluation_of_omega.pdf',dpi=6000)

# plt.title('Analysis of $O_{t}$ for permutation RBA',fontsize=32)
# plt.savefig('./plots/PermutationRBA_Omega.pdf',dpi=6000)
# plt.title('Analysis of $\Omega^+$ for intentional RBA',fontsize=32)
# plt.savefig('./plots/IntentionalRBA_LVLM.pdf',dpi=6000)

# plt.xlabel('Test data setting',fontsize=22)
# plt.title('Evaluation of $\Omega$',fontsize=22)
# plt.savefig('./plots/MobilePhone_with_instructions.pdf',dpi=6000)


# plt.title('Physical-world Evaluation of $\Pi\'$',fontsize=22)
# plt.savefig('./plots/AllImages_with_instructions.pdf',dpi=6000)

#plt.xlabel('$r_s$ (°)',fontsize=14)
#plt.title('$r_p$=120° , $b_l$=0.6 , $b_u$=0.8',fontsize=14)
#plt.savefig('Ablation_Slight.pdf',dpi=6000)

#plt.xlabel('$b_l$',fontsize=14)
#plt.title('$r_s$=15° , $r_p$=120° , $b_u$=0.8',fontsize=14)
#plt.savefig('Ablation_Scaling_lower_bound.pdf',dpi=6000)

#plt.xlabel('$b_u$',fontsize=14)
#plt.title('$r_s$=15° , $r_p$=120° , $b_l$=0.6',fontsize=14)
#plt.savefig('Ablation_Scaling_upper_bound.pdf',dpi=6000)
plt.show()