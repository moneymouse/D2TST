import csv
import requests
import pandas as pd
from lxml import etree


def main():
    for i in range(1,730):
        if i>1:
            url=f'https://www.zhengzhou.gov.cn/news1/index_{i}.jhtml'
        else:
            url=f'https://www.zhengzhou.gov.cn/news1/index.jhtml'
        print(i)
        headers={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36'}
        resp=requests.get(url=url,headers=headers)
        html=etree.HTML(resp.text)
        li_list=html.xpath('//div[@class="common-list division page-list"]/a')
        for a in li_list:
            try:
                title=''.join(a.xpath('./@title'))
                date=''.join(a.xpath('.//em[1]/text()'))
                source = ''.join(a.xpath('.//em[2]/text()')).replace('来源：','')
                link=''.join(a.xpath('./@href'))
                print(title,date,source,link)
                content=get_content(link)
                with open('data.csv','a',newline='',encoding='utf-8-sig') as f:
                    w=csv.writer(f)
                    w.writerow([title,date,source,link,content])
            except:
                pass



def get_content(link):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36'}
    resp = requests.get(url=link, headers=headers)
    html = etree.HTML(resp.text)
    p_list = html.xpath('//div[@class="content-txt"]/p')
    content=[]
    for p in p_list:
        content.append(''.join(p.xpath('.//text()')))
    content=''.join(content)
    return content


if __name__=="__main__":
    main()
    df=pd.read_csv('data.csv',header=None)
    df=df.drop_duplicates()
    df.columns=['标题','发布日期','来源','链接','正文']
    df.to_excel('数据.xlsx',index=False)

