Welcome to the DeepLearning-Wiki wiki!

---

### Reference
- [Attention is All You Need](https://arxiv.org/pdf/1706.03762.pdf)
- [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)
- [DETR Github](https://github.com/facebookresearch/detr)
- [어텐션 메커니즘과 transformer(self-attention)](https://medium.com/platfarm/%EC%96%B4%ED%85%90%EC%85%98-%EB%A9%94%EC%BB%A4%EB%8B%88%EC%A6%98%EA%B3%BC-transfomer-self-attention-842498fd3225)
- [Hugging Face - DETR](https://huggingface.co/docs/transformers/model_doc/detr)

<br>

## DETR Review
- [Backbone](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Backbone)
- [Transformer](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Transformer)
- [DETR](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/DETR)
- [Hungarian Matcher](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/HungarianMatcher)
- [Set Criterion](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Set-Criterion)
- [Config](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/Config)

<br>

## Questions
### Object_queries
- [Why use nn.Embedding for object query in the first decoder layer? #225](https://github.com/facebookresearch/detr/issues/225)
- Decoder Layer의 첫단에 들어가기 전에, `torch.zeros_like(query_embed)`를 통해 0으로 초기화가 진행된다. 이 후에는 학습을 통해 object_queries가 업데이트 된다.

```python
self.query_embed = nn.Embedding(num_queries, hidden_dim)
```
- [query_embed_1](https://github.com/facebookresearch/detr/blob/5e66b4cd15b2b182da347103dd16578d28b49d69/models/detr.py#L39)

<br>

```python
    def forward(self, src, mask, query_embed, pos_embed):
        # flatten NxCxHxW to HWxNxC
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                          pos=pos_embed, query_pos=query_embed)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)
```
- [query_embed_2](https://github.com/facebookresearch/detr/blob/5e66b4cd15b2b182da347103dd16578d28b49d69/models/transformer.py#L52)

<br>

## Shape of Feed Forward Network after Decoder Layer
- [FFN shape](https://github.com/Jarvis-Geun/DeepLearning-Wiki/wiki/DETR)

### pred_logits(class)  
➡️ `[decoder_layers, batch_size, num_queries(=100), num_classes+1(=92)]`

### pred_boxes(bbox)
➡️ `[decoder_layers, batch_size, num_queries, 4(=box_coordinates[center_x, center_y, height, width])]`