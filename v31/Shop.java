package lab.spa.recover;

import android.app.Activity;
import android.os.Bundle;
import android.widget.*;
import android.view.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import java.io.*;
import org.json.JSONObject;

public class Shop extends Activity {
    LinearLayout root;
    int choice=0, cart=0, layoutSeed=0;
    String ink="#182F42", muted="#496479", accent="#046F61", paper="#F2F6F7";
    int dp(int n) {return Math.round(n*getResources().getDisplayMetrics().density);}
    int color(String c) {return Color.parseColor(c);}
    GradientDrawable bg(String fill,String stroke,int radius) {
        GradientDrawable b=new GradientDrawable();
        b.setColor(color(fill)); b.setCornerRadius(dp(radius)); b.setStroke(dp(1),color(stroke));return b;
    }
    LinearLayout.LayoutParams box(int w,int h,int gap) {
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(w,h);p.topMargin=dp(gap);return p;
    }
    TextView label(String s,int size,String col,int gap,boolean bold) {
        TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color(col));
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(t,box(-1,-2,gap));return t;
    }
    Button button(String s,String id,boolean active,View.OnClickListener f) {
        Button b=new Button(this);b.setText(s);b.setAllCaps(false);b.setTextSize(16);
        b.setContentDescription(id);b.setTextColor(color(active?"#FFFFFF":ink));
        b.setBackground(bg(active?accent:"#FFFFFF",active?accent:"#C8D5D9",12));
        b.setOnClickListener(f);return b;
    }
    void save() {
        try(FileOutputStream out=openFileOutput("state.json",MODE_PRIVATE)) {
            JSONObject state=new JSONObject().put("layout",layoutSeed).put("selected",choice)
              .put("cart",cart).put("qty",cart==0?0:1).put("price_cents",cart==0?0:6900)
              .put("sku",cart==0?"":"navy-"+cart);
            out.write(state.toString().getBytes("UTF-8"));
        } catch(Exception ex) {throw new RuntimeException(ex);}
    }
    void render() {
        root.removeAllViews();
        label("FIELD     /     LOCAL SHOP",13,accent,0,true);
        label(cart==0?"Travel tumbler":"Your list",28,ink,7,true);
        label(cart==0?"Navy blue    ·    ¥69.00":"1 item    ·    Saved on this device",15,muted,4,false);
        View cup=new View(this) {
            protected void onDraw(Canvas c) {
                Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
                float x=getWidth()/2f,y=getHeight()/2f;
                p.setColor(color("#BAD1D1"));c.drawOval(x-dp(45),y+dp(48),x+dp(45),y+dp(55),p);
                p.setColor(color("#183B60"));c.drawRoundRect(x-dp(30),y-dp(44),x+dp(30),y+dp(50),dp(10),dp(10),p);
                p.setColor(color("#305979"));c.drawRoundRect(x-dp(24),y-dp(31),x-dp(17),y+dp(41),dp(4),dp(4),p);
                p.setColor(color("#101E33"));c.drawRoundRect(x-dp(33),y-dp(53),x+dp(33),y-dp(37),dp(5),dp(5),p);
                p.setColor(Color.WHITE);p.setTextSize(dp(9));c.drawText("FIELD",x-dp(10),y+dp(10),p);
            }
        };
        cup.setBackground(bg("#E2EFEC","#E2EFEC",16));
        root.addView(cup,box(-1,dp(142),15));
        if(cart==0) {
            label("Capacity",17,ink,16,true);
            LinearLayout row=new LinearLayout(this);root.addView(row,box(-1,dp(50),9));
            for(int i=0;i<2;i++) {
                final int ml=((layoutSeed+i)%2==0)?350:500;
                Button b=button(ml+" mL","option-"+ml,choice==ml,v->{choice=ml;render();});
                b.setSelected(choice==ml);
                LinearLayout.LayoutParams lp=box(0,-1,0);lp.weight=1;lp.leftMargin=i*dp(10);row.addView(b,lp);
            }
            label(choice==0?"Choose one capacity":"Selected    "+choice+" mL",15,muted,11,false);
            Button add=button("Add to list","add",true,v->{if(choice!=0){cart=choice;render();}});
            add.setEnabled(choice!=0);add.setAlpha(choice==0?.45f:1f);root.addView(add,box(-1,dp(52),17));
        } else {
            label("Travel tumbler   × 1",20,ink,20,true);
            label("Navy blue    /    "+cart+" mL    /    ¥69.00",16,accent,9,true);
            root.addView(button("Remove and choose again","remove",false,v->{cart=0;choice=0;render();}),box(-1,dp(52),23));
        }
        label("Test catalog only   ·   No payment",12,muted,14,false);
        save();
    }
    public void onCreate(Bundle b) {
        super.onCreate(b);
        layoutSeed=getIntent().getIntExtra("layout",0)&1;
        getWindow().setStatusBarColor(color(paper));
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);
        root=new LinearLayout(this);root.setOrientation(LinearLayout.VERTICAL);root.setPadding(dp(21),dp(21),dp(21),dp(20));
        root.setBackgroundColor(color(paper));
        setContentView(root);render();
    }
}
