package lab.spa.awobserver;
import android.app.Instrumentation;
import android.app.UiAutomation;
import android.os.Bundle;
import android.graphics.Rect;
import android.view.accessibility.AccessibilityNodeInfo;
import org.json.*;
/** Read a single tree on a continuously updating screen. Never perform actions. */
public class Inspect extends Instrumentation {
    JSONArray rows=new JSONArray();
    String str(CharSequence s){return s==null?"":s.toString();}
    void visit(AccessibilityNodeInfo a) throws Exception {
        if(a==null)return;
        String pkg=str(a.getPackageName());
        if(!pkg.equals("com.android.deskclock") && !pkg.equals("com.android.contacts"))return;
        Rect r=new Rect();
        a.getBoundsInScreen(r);
        String id=str(a.getViewIdResourceName());
        String cls=str(a.getClassName());
        rows.put(new JSONObject().put("text",str(a.getText())).put("desc",str(a.getContentDescription()))
            .put("pkg",pkg).put("id",id.substring(id.lastIndexOf('/')+1)).put("cls",cls.substring(cls.lastIndexOf('.')+1))
            .put("box",new JSONArray(new int[]{r.left,r.top,r.right,r.bottom})).put("click",a.isClickable()).put("focus",a.isFocused()));
        for(int i=0;i<a.getChildCount();i++)visit(a.getChild(i));
    }
    public void onCreate(Bundle b){super.onCreate(b);start();}
    public void onStart(){
        Bundle result=new Bundle();
        try{
            UiAutomation u=getUiAutomation(UiAutomation.FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES);
            android.accessibilityservice.AccessibilityServiceInfo info=u.getServiceInfo();
            info.flags|=android.accessibilityservice.AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS;
            u.setServiceInfo(info);
            for(int i=0;i<10 && rows.length()==0;i++){Thread.sleep(80);visit(u.getRootInActiveWindow());}
            result.putString("rows",rows.toString());finish(-1,result);
        }catch(Exception e){result.putString("error",e.toString());finish(1,result);}
    }
}
