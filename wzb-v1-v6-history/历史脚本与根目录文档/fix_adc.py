import re

with open('/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py', 'r') as f:
    content = f.read()

old = '''    def forward(self, h_current, h_prev, t, T_remaining):
        delta = h_current - h_prev'''

new = '''    def forward(self, h_current, h_prev, t, T_remaining):
        if h_current.dim() == 2:
            h_current = h_current.unsqueeze(0)
        if h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)
        delta = h_current - h_prev'''

content = content.replace(old, new)

with open('/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py', 'w') as f:
    f.write(content)

print('OK - SegmentLevelADC fixed')
