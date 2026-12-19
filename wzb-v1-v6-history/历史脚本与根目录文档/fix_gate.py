import re

with open('/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py', 'r') as f:
    content = f.read()

old = '''            h_list_for_agg.append((h_t_interim, confidence))
            
            gate = torch.sigmoid(self.loop_state_gate(
                torch.cat([h_prev[:, 0], h_t_interim[:, 0]], dim=-1)
            ))'''

new = '''            h_list_for_agg.append((h_t_interim, confidence))

            gate_input_prev = h_prev[:, 0] if h_prev.dim() == 3 else h_prev[0]
            gate_input_curr = h_t_interim[:, 0] if h_t_interim.dim() == 3 else h_t_interim[0]
            if gate_input_prev.dim() != gate_input_curr.dim():
                if gate_input_prev.dim() > gate_input_curr.dim():
                    gate_input_curr = gate_input_curr.unsqueeze(0)
                else:
                    gate_input_prev = gate_input_prev.unsqueeze(0)
            gate = torch.sigmoid(self.loop_state_gate(
                torch.cat([gate_input_prev, gate_input_curr], dim=-1)
            ))'''

content = content.replace(old, new)

with open('/REDACTED_HOME/minimind-o-master/model/model_v52_3b.py', 'w') as f:
    f.write(content)

print('OK - Gate dim fix applied')
