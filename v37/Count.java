package lab.spa.counts;
import android.app.Instrumentation;
import android.app.UiAutomation;
import android.os.Bundle;
import android.view.accessibility.AccessibilityNodeInfo;
import android.accessibilityservice.AccessibilityServiceInfo;
import org.json.*;
/** Read the platform's selection count and item order only, after termination. */
public class Count extends Instrumentation {
    JSONArray items=new JSONArray();
    void visit(AccessibilityNodeInfo a) throws Exception {
        if(a==null)return;
        String pkg=String.valueOf(a.getPackageName());
        if(!pkg.equals("com.android.documentsui")&&!pkg.equals("com.android.contacts"))return;
        String id=String.valueOf(a.getViewIdResourceName());
        id=id.substring(id.lastIndexOf('/')+1);
        if(id.equals("action_bar_title")||id.equals("selection_count_text")||id.equals("title")||id.equals("cliv_name_textview"))
            items.put(new JSONObject().put("id",id).put("text",String.valueOf(a.getText())).put("pkg",pkg));
        for(int i=0;i<a.getChildCount();i++)visit(a.getChild(i));
    }
    public void onCreate(Bundle b){super.onCreate(b);start();}
    public void onStart(){
        Bundle result=new Bundle();
        try{
            UiAutomation u=getUiAutomation(UiAutomation.FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES);
            AccessibilityServiceInfo info=u.getServiceInfo();
            info.flags|=AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS;
            u.setServiceInfo(info);
            for(int i=0;i<8&&items.length()==0;i++){Thread.sleep(60);visit(u.getRootInActiveWindow());}
            result.putString("rows",items.toString());finish(-1,result);
        }catch(Exception ex){result.putString("error",ex.toString());finish(1,result);}
    }
}
